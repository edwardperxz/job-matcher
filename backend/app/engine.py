"""Motor de JobMatcher: carga de artefactos, matching, búsqueda y similitud.

Todo el scoring está vectorizado con numpy/scipy: una recomendación sobre los
~142k empleos tarda milisegundos, en lugar del bucle fila a fila del notebook.
En ejecución no se usa pandas: los empleos se cargan como listas y arrays de
numpy, y los textos largos se leen de SQLite solo cuando se muestran. Así la
API cabe en ~300 MB de RAM.
"""
from __future__ import annotations

import json
import logging
import random
import re
import sqlite3
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from . import nlp

log = logging.getLogger("jobmatcher.engine")


# ---------------------------------------------------------------------------
# Modelo TF-IDF entrenado en el notebook 02 (vocabulario + IDF exportados a JSON).
# Implementación propia equivalente a sklearn.TfidfVectorizer.transform: así la
# API no necesita importar scikit-learn (~70 MB menos de RAM) y no depende de su versión.
# ---------------------------------------------------------------------------
class TfidfModel:
    def __init__(self, cfg: dict):
        p = cfg["params"]
        self.vocabulary: dict[str, int] = cfg["vocabulary"]
        self.idf = np.asarray(cfg["idf"], dtype=np.float64)
        self.stop_words = frozenset(cfg["stop_words_list"])
        self.token_re = re.compile(p["token_pattern"])
        self.ngram_min, self.ngram_max = p["ngram_range"]
        self.lowercase = p["lowercase"]
        assert p["norm"] == "l2" and p["use_idf"] and not p["sublinear_tf"]

    def _term_ids(self, doc: str) -> list[int]:
        if self.lowercase:
            doc = doc.lower()
        tokens = [t for t in self.token_re.findall(doc) if t not in self.stop_words]
        vocab, ids = self.vocabulary, []
        for n in range(self.ngram_min, self.ngram_max + 1):
            for k in range(len(tokens) - n + 1):
                j = vocab.get(tokens[k] if n == 1 else " ".join(tokens[k:k + n]))
                if j is not None:
                    ids.append(j)
        return ids

    def transform(self, docs) -> sp.csr_matrix:
        indptr, indices, data = [0], [], []
        for doc in docs:
            ids = self._term_ids(doc or "")
            if ids:
                terms, counts = np.unique(np.asarray(ids, dtype=np.int64), return_counts=True)
                w = counts * self.idf[terms]
                w /= np.sqrt((w * w).sum())
                indices.append(terms)
                data.append(w)
            indptr.append(indptr[-1] + (len(ids) and len(terms)))
        indices = np.concatenate(indices).astype(np.int32) if indices else np.array([], dtype=np.int32)
        data = np.concatenate(data).astype(np.float32) if data else np.array([], dtype=np.float32)
        return sp.csr_matrix((data, indices, np.asarray(indptr, dtype=np.int64)), shape=(len(indptr) - 1, len(self.idf)))


def load_tfidf(model_path: Path) -> TfidfModel:
    return TfidfModel(json.loads(Path(model_path).read_text(encoding="utf-8")))


def _skills_matrix(skills_col: list[str]) -> sp.csr_matrix:
    """Matriz binaria empleos x skills (vocabulario de nlp.SKILL_NAMES)."""
    index = {s: i for i, s in enumerate(nlp.SKILL_NAMES)}
    rows, cols = [], []
    for r, skills in enumerate(skills_col):
        for s in _split(skills):
            j = index.get(s)
            if j is not None:
                rows.append(r)
                cols.append(j)
    data = np.ones(len(rows), dtype=np.float32)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(skills_col), len(index)))


def _top_k(scores: np.ndarray, k: int) -> np.ndarray:
    k = min(k, len(scores))
    if k <= 0:
        return np.array([], dtype=int)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx], kind="stable")]


class JobIndex:
    """Índice en memoria de los empleos.

    `jobs` es el contenido de artifacts/jobs.json: columnas como listas, y las
    columnas repetitivas (empresa, keyword, sector) como {"values": [...], "codes": [...]}.
    """

    def __init__(self, jobs: dict, tfidf: sp.csr_matrix, vectorizer: TfidfModel, details_db: Path | None = None):
        self.ids: list[str] = jobs["id"]
        self.positions: list[str] = jobs["position"]
        self.skills_str: list[str] = jobs["skills"]
        self.companies: list[str] = jobs["company"]["values"]
        self.company_codes = np.asarray(jobs["company"]["codes"], dtype=np.int32)
        self.keywords: list[str] = jobs["primary_keyword"]["values"]
        self.keyword_codes = np.asarray(jobs["primary_keyword"]["codes"], dtype=np.int32)
        self.sectors: list[str] = jobs["sector"]["values"]
        self.sector_codes = np.asarray(jobs["sector"]["codes"], dtype=np.int32)
        self.exp = np.asarray(jobs["exp_years"], dtype=np.float32)
        self.english = np.asarray(jobs["english_level"], dtype=np.float32)
        self.n = len(self.ids)

        self.details_db = details_db
        self.tfidf = tfidf.tocsr().astype(np.float32, copy=False)
        self.vectorizer = vectorizer
        self.id_to_idx = {jid: i for i, jid in enumerate(self.ids)}
        self.skills = _skills_matrix(self.skills_str)
        self.skills_csc = self.skills.tocsc()
        self.n_required = np.asarray(self.skills.sum(axis=1)).ravel()
        self._position_lower = [p.lower() for p in self.positions]
        self._precompute_dashboard()
        log.info("JobIndex listo: %s empleos, tfidf %s", self.n, self.tfidf.shape)

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, artifacts_dir: Path, model_path: Path) -> "JobIndex":
        artifacts_dir = Path(artifacts_dir)
        with open(artifacts_dir / "jobs.json", encoding="utf-8") as f:
            jobs = json.load(f)
        tfidf = sp.load_npz(artifacts_dir / "tfidf.npz")
        index = cls(jobs, tfidf, load_tfidf(model_path), artifacts_dir / "details.sqlite")
        _release_memory()
        return index

    # ------------------------------------------------------------- helpers
    def _details(self, job_ids: list[str], columns: str) -> dict[str, tuple]:
        """Lee textos de details.sqlite solo para los empleos que se van a mostrar."""
        if not self.details_db or not job_ids:
            return {}
        marks = ",".join("?" * len(job_ids))
        with sqlite3.connect(f"file:{self.details_db}?mode=ro", uri=True) as db:
            rows = db.execute(f"SELECT id, {columns} FROM details WHERE id IN ({marks})", job_ids).fetchall()
        return {r[0]: r[1:] for r in rows}

    def _briefs(self, indices) -> list[dict]:
        indices = [int(i) for i in indices]
        snippets = self._details([self.ids[i] for i in indices], "snippet")
        return [
            {
                "job_id": self.ids[i],
                "position": self.positions[i],
                "company": self.companies[self.company_codes[i]],
                "sector": self.sectors[self.sector_codes[i]],
                "exp_required": int(self.exp[i]),
                "english_required": int(self.english[i]),
                "description": snippets.get(self.ids[i], ("",))[0],
            }
            for i in indices
        ]

    def _query_vector(self, text: str) -> sp.csr_matrix:
        return self.vectorizer.transform([text])

    def random_job_id(self) -> str:
        return self.ids[random.randrange(self.n)]

    # ------------------------------------------------------ recommendations
    def score_profile(self, profile: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Score 0-100 de cada empleo para el perfil (misma lógica que el notebook:
        skills 40, experiencia 30, inglés 20, sector 10)."""
        cand_skills = {nlp.normalize_skill(s) for s in profile.get("skills", [])}
        cols = [nlp.SKILL_NAMES.index(s) for s in cand_skills if s in nlp.SKILL_NAMES]

        # Skills (40)
        if cols:
            overlap = np.asarray(self.skills_csc[:, cols].sum(axis=1)).ravel()
        else:
            overlap = np.zeros(self.n, dtype=np.float32)
        # 70%: cuánto de lo que pide el empleo cubre el candidato.
        # 30%: cuánto de lo que sabe el candidato usa el empleo (evita que una oferta
        #      que solo pide "sql" saque 40/40 a un perfil Python/Django/Docker).
        job_cov = np.where(self.n_required > 0, overlap / np.maximum(self.n_required, 1), 0.5)
        cand_cov = overlap / len(cols) if cols else np.zeros_like(job_cov)
        skills = (0.7 * job_cov + 0.3 * cand_cov) * 40

        # Experiencia (30): penaliza más la falta que el exceso (lógica de la celda "Refinar scoring").
        cand_exp = float(profile.get("years_experience", 0) or 0)
        diff = cand_exp - self.exp
        experience = np.where(
            diff >= 0,
            np.where(diff <= 5, 30 - diff * 2, 30 - (10 + (diff - 5))),
            30 + diff * 5,
        )
        experience = np.clip(experience, 0, 30)

        # Inglés (20): -5 por cada nivel por debajo del requerido; tener más nivel no penaliza.
        cand_en = float(profile.get("english_level", 0) or 0)
        english = np.clip(20 - np.maximum(self.english - cand_en, 0) * 5, 0, 20)

        # Sector (10)
        code = self.sectors.index(profile.get("sector")) if profile.get("sector") in self.sectors else -1
        sector = np.where(self.sector_codes == code, 10.0, 5.0)

        total = skills + experience + english + sector
        return total, {"skills": skills, "experience": experience, "english": english, "sector": sector}

    def recommend(self, profile: dict, top_n: int = 10) -> list[dict]:
        total, parts = self.score_profile(profile)
        # Desempate con similitud semántica TF-IDF entre el perfil y la descripción
        query = " ".join(list(profile.get("skills", [])) + [str(profile.get("sector", ""))])
        sem = (self.tfidf @ self._query_vector(query).T).toarray().ravel()
        ranking = total + sem * 0.5  # sem ∈ [0,1]: solo reordena empleos con score casi igual
        top = _top_k(ranking, top_n)
        out = self._briefs(top)
        for i, item in zip(top, out):
            item.update({
                "match_score": round(float(total[i]), 1),
                "skills_match": round(float(parts["skills"][i]), 1),
                "experience_match": round(float(parts["experience"][i]), 1),
                "exp_match": round(float(parts["experience"][i]), 1),
                "english_match": round(float(parts["english"][i]), 1),
                "sector_match": round(float(parts["sector"][i]), 1),
                "semantic_similarity": round(float(sem[i]), 3),
            })
        return out

    # --------------------------------------------------------------- search
    def search(self, query: str, top_n: int = 10) -> list[dict]:
        q = self._query_vector(query)
        if q.nnz > 0:
            sims = (self.tfidf @ q.T).toarray().ravel()
        else:
            sims = np.zeros(self.n, dtype=np.float32)
        # El modelo tiene 300 términos: reforzamos con coincidencias en el título
        # para que consultas como "react developer" o "golang" den buenos resultados.
        words = [w for w in re.findall(r"[a-z0-9+#.]{2,}", query.lower()) if w not in _STOP]
        if words:
            title_hits = np.zeros(self.n, dtype=np.float32)
            for w in words:
                title_hits += np.fromiter((w in p for p in self._position_lower), dtype=np.float32, count=self.n)
            sims = 0.7 * sims + 0.3 * title_hits / len(words)
        if not sims.any():
            return []
        top = [i for i in _top_k(sims, top_n) if sims[i] > 0]
        out = self._briefs(top)
        for i, item in zip(top, out):
            item["similarity"] = round(float(sims[i]), 3)
        return out

    def similar(self, job_id: str, top_n: int = 5) -> list[dict] | None:
        i = self.id_to_idx.get(job_id)
        if i is None:
            return None
        sims = (self.tfidf @ self.tfidf[i].T).toarray().ravel()
        sims[i] = -1
        # Evitar duplicados exactos (misma oferta republicada por la misma empresa)
        same_company = np.flatnonzero(self.company_codes == self.company_codes[i])
        title = self._position_lower[i]
        dupes = [j for j in same_company if self._position_lower[j] == title]
        sims[dupes] -= 0.5
        top = _top_k(sims, top_n)
        out = self._briefs(top)
        for j, item in zip(top, out):
            item["similarity"] = round(float(max(sims[j], 0)), 3)
        return out

    def job(self, job_id: str) -> dict | None:
        i = self.id_to_idx.get(job_id)
        if i is None:
            return None
        description, published = self._details([job_id], "description, published").get(job_id, ("", None))
        return {
            "id": job_id,
            "position": self.positions[i],
            "company": self.companies[self.company_codes[i]],
            "description": description,
            "exp_required": int(self.exp[i]),
            "english_required": int(self.english[i]),
            "skills": _split(self.skills_str[i]),
            "sector": self.sectors[self.sector_codes[i]],
            "primary_keyword": self.keywords[self.keyword_codes[i]],
            "published": published,
        }

    def skill_match(self, job_id: str, candidate_skills: list[str]) -> dict | None:
        i = self.id_to_idx.get(job_id)
        if i is None:
            return None
        required = _split(self.skills_str[i])
        cand = sorted({nlp.normalize_skill(s) for s in candidate_skills if s.strip()})
        matched = sorted(set(cand) & set(required))
        pct = len(matched) / len(required) * 100 if required else 0.0
        labels = sorted(set(cand) | set(required))
        return {
            "job_id": job_id,
            "candidate_skills": cand,
            "required_skills": required,
            "matched_skills": matched,
            "missing_skills": sorted(set(required) - set(cand)),
            "match_percentage": round(pct, 2),
            "skill_match_percentage": round(pct, 2),
            "visualization_data": {
                "labels": labels,
                "candidate_values": [int(s in cand) for s in labels],
                "required_values": [int(s in required) for s in labels],
            },
        }

    # ------------------------------------------------------------ dashboard
    def _precompute_dashboard(self) -> None:
        n = self.n

        def counts(codes: np.ndarray, values: list[str]) -> list[tuple[str, int]]:
            c = np.bincount(codes, minlength=len(values))
            order = np.argsort(-c, kind="stable")
            return [(values[k], int(c[k])) for k in order if c[k] > 0]

        companies = counts(self.company_codes, self.companies)
        sectors = counts(self.sector_codes, self.sectors)
        keywords = counts(self.keyword_codes, self.keywords)
        self.stats = {
            "jobs": n,
            "total_jobs": n,
            "sectors": len(sectors),
            "companies": len(companies),
            "avg_exp_required": round(float(self.exp.mean()), 2),
            "top_keywords": dict(keywords[:5]),
        }
        self.top_companies = [
            {"name": c, "job_count": k, "percentage": round(k / n * 100, 2)} for c, k in companies[:20]
        ]
        labels = {0: "Sin experiencia", 1: "1 año", 2: "2 años", 3: "3 años", 5: "5+ años"}
        years, exp_counts = np.unique(self.exp.astype(int), return_counts=True)
        self.exp_distribution = [
            {"range": labels.get(int(e), f"{int(e)} años"), "count": int(k), "percentage": round(k / n * 100, 2)}
            for e, k in zip(years, exp_counts)
        ]
        skill_counts = np.asarray(self.skills.sum(axis=0)).ravel()
        top_sk = np.argsort(-skill_counts)[:10]
        self.summary = {
            "total_jobs": n,
            "total_companies": len(companies),
            "total_sectors": len(sectors),
            "avg_experience": float(self.exp.mean()),
            "sectors": [{"sector": s, "count": k, "percentage": round(k / n * 100, 2)} for s, k in sectors],
            "top_skills": [{"skill": nlp.SKILL_NAMES[i], "count": int(skill_counts[i])} for i in top_sk],
        }


_STOP = {"and", "or", "the", "for", "with", "developer", "engineer", "de", "en", "y", "remote", "job"}


def _split(skills: str) -> list[str]:
    return [s for s in str(skills or "").split("|") if s]


def _release_memory() -> None:
    """Devuelve al sistema la memoria libre que malloc retiene tras la carga."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def snippet(text: str, n: int = 220) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"
