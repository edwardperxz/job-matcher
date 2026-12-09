"""Motor de JobMatcher: carga de artefactos, matching, búsqueda y similitud.

Todo el scoring está vectorizado con numpy/scipy: una recomendación sobre los
~142k empleos tarda milisegundos, en lugar del bucle fila a fila del notebook.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from . import nlp

log = logging.getLogger("jobmatcher.engine")


# ---------------------------------------------------------------------------
# Modelo TF-IDF entrenado en el notebook 02 (exportado a JSON para no depender
# de la versión de scikit-learn con la que se hizo el pickle)
# ---------------------------------------------------------------------------
def load_tfidf(model_path: Path) -> TfidfVectorizer:
    cfg = json.loads(Path(model_path).read_text(encoding="utf-8"))
    p = cfg["params"]
    vec = TfidfVectorizer(
        vocabulary=cfg["vocabulary"],
        ngram_range=tuple(p["ngram_range"]),
        lowercase=p["lowercase"],
        stop_words=p["stop_words"],
        norm=p["norm"],
        smooth_idf=p["smooth_idf"],
        sublinear_tf=p["sublinear_tf"],
        use_idf=p["use_idf"],
        token_pattern=p["token_pattern"],
        dtype=np.float32,
    )
    vec._validate_vocabulary()
    vec.idf_ = np.asarray(cfg["idf"], dtype=np.float64)
    return vec


def _skills_matrix(skills_col: pd.Series) -> sp.csr_matrix:
    """Matriz binaria empleos x skills (vocabulario de nlp.SKILL_NAMES)."""
    index = {s: i for i, s in enumerate(nlp.SKILL_NAMES)}
    rows, cols = [], []
    for r, skills in enumerate(skills_col):
        for s in skills:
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
    def __init__(self, jobs: pd.DataFrame, tfidf: sp.csr_matrix, vectorizer: TfidfVectorizer):
        self.jobs = jobs.reset_index(drop=True)
        self.tfidf = tfidf.tocsr().astype(np.float32)
        self.vectorizer = vectorizer
        self.id_to_idx = {jid: i for i, jid in enumerate(self.jobs["id"])}

        self.exp = self.jobs["exp_years"].to_numpy(dtype=np.float32)
        self.english = self.jobs["english_level"].to_numpy(dtype=np.float32)
        self.sector = self.jobs["sector"].to_numpy(dtype=object)
        self.skills = _skills_matrix(self.jobs["skills"])
        self.skills_csc = self.skills.tocsc()
        self.n_required = np.asarray(self.skills.sum(axis=1)).ravel()
        self._position_lower = self.jobs["position"].str.lower().to_numpy(dtype=object)
        self._precompute_dashboard()
        log.info("JobIndex listo: %s empleos, tfidf %s", len(self.jobs), self.tfidf.shape)

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, artifacts_dir: Path, model_path: Path) -> "JobIndex":
        artifacts_dir = Path(artifacts_dir)
        jobs = pd.read_parquet(artifacts_dir / "jobs.parquet")
        jobs["skills"] = jobs["skills"].fillna("").map(lambda s: [x for x in s.split("|") if x])
        tfidf = sp.load_npz(artifacts_dir / "tfidf.npz")
        return cls(jobs, tfidf, load_tfidf(model_path))

    # ------------------------------------------------------------- helpers
    def _job_brief(self, i: int) -> dict:
        row = self.jobs.iloc[i]
        return {
            "job_id": row["id"],
            "position": row["position"],
            "company": row["company"],
            "sector": row["sector"],
            "exp_required": int(row["exp_years"]),
            "english_required": int(row["english_level"]),
            "description": _snippet(row["description"]),
        }

    def _query_vector(self, text: str) -> sp.csr_matrix:
        return self.vectorizer.transform([text]).astype(np.float32)

    # ------------------------------------------------------ recommendations
    def score_profile(self, profile: dict) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Score 0-100 de cada empleo para el perfil (misma lógica que el notebook:
        skills 40, experiencia 30, inglés 20, sector 10)."""
        cand_skills = {nlp.normalize_skill(s) for s in profile.get("skills", [])}
        cols = [nlp.SKILL_NAMES.index(s) for s in cand_skills if s in nlp.SKILL_NAMES]

        # Skills (40): % de las skills requeridas que el candidato tiene.
        if cols:
            overlap = np.asarray(self.skills_csc[:, cols].sum(axis=1)).ravel()
        else:
            overlap = np.zeros(len(self.jobs), dtype=np.float32)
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
        sector = np.where(self.sector == profile.get("sector"), 10.0, 5.0)

        total = skills + experience + english + sector
        return total, {"skills": skills, "experience": experience, "english": english, "sector": sector}

    def recommend(self, profile: dict, top_n: int = 10) -> list[dict]:
        total, parts = self.score_profile(profile)
        # Desempate con similitud semántica TF-IDF entre el perfil y la descripción
        query = " ".join(list(profile.get("skills", [])) + [str(profile.get("sector", ""))])
        sem = (self.tfidf @ self._query_vector(query).T).toarray().ravel()
        ranking = total + sem * 0.5  # sem ∈ [0,1] -> no cambia el orden entre scores distintos en >0.5
        out = []
        for i in _top_k(ranking, top_n):
            item = self._job_brief(int(i))
            item.update({
                "match_score": round(float(total[i]), 1),
                "skills_match": round(float(parts["skills"][i]), 1),
                "experience_match": round(float(parts["experience"][i]), 1),
                "exp_match": round(float(parts["experience"][i]), 1),
                "english_match": round(float(parts["english"][i]), 1),
                "sector_match": round(float(parts["sector"][i]), 1),
                "semantic_similarity": round(float(sem[i]), 3),
            })
            out.append(item)
        return out

    # --------------------------------------------------------------- search
    def search(self, query: str, top_n: int = 10) -> list[dict]:
        q = self._query_vector(query)
        if q.nnz > 0:
            sims = (self.tfidf @ q.T).toarray().ravel()
        else:
            sims = np.zeros(len(self.jobs), dtype=np.float32)
        # El modelo tiene 300 términos: reforzamos con coincidencias en el título
        # para que consultas como "react developer" o "golang" den buenos resultados.
        words = [w for w in re.findall(r"[a-z0-9+#.]{2,}", query.lower()) if w not in _STOP]
        if words:
            title_hits = np.zeros(len(self.jobs), dtype=np.float32)
            for w in words:
                title_hits += np.fromiter((w in p for p in self._position_lower), dtype=np.float32, count=len(self.jobs))
            sims = 0.7 * sims + 0.3 * title_hits / len(words)
        if not sims.any():
            return []
        out = []
        for i in _top_k(sims, top_n):
            if sims[i] <= 0:
                break
            item = self._job_brief(int(i))
            item["similarity"] = round(float(sims[i]), 3)
            out.append(item)
        return out

    def similar(self, job_id: str, top_n: int = 5) -> list[dict] | None:
        i = self.id_to_idx.get(job_id)
        if i is None:
            return None
        sims = (self.tfidf @ self.tfidf[i].T).toarray().ravel()
        sims[i] = -1
        # Evitar duplicados exactos (misma oferta republicada)
        same_title = (self._position_lower == self._position_lower[i]) & (self.jobs["company"].to_numpy() == self.jobs.at[i, "company"])
        sims[same_title] -= 0.5
        out = []
        for j in _top_k(sims, top_n):
            item = self._job_brief(int(j))
            item["similarity"] = round(float(max(sims[j], 0)), 3)
            out.append(item)
        return out

    def job(self, job_id: str) -> dict | None:
        i = self.id_to_idx.get(job_id)
        if i is None:
            return None
        row = self.jobs.iloc[i]
        return {
            "id": row["id"],
            "position": row["position"],
            "company": row["company"],
            "description": row["description"],
            "exp_required": int(row["exp_years"]),
            "english_required": int(row["english_level"]),
            "skills": list(row["skills"]),
            "sector": row["sector"],
            "primary_keyword": row["primary_keyword"],
            "published": row.get("published"),
        }

    def skill_match(self, job_id: str, candidate_skills: list[str]) -> dict | None:
        i = self.id_to_idx.get(job_id)
        if i is None:
            return None
        required = list(self.jobs.at[i, "skills"])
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
        n = len(self.jobs)
        companies = self.jobs["company"].value_counts()
        sectors = self.jobs["sector"].value_counts()
        self.stats = {
            "jobs": n,
            "total_jobs": n,
            "sectors": int(sectors.size),
            "companies": int(companies.size),
            "avg_exp_required": round(float(self.exp.mean()), 2),
            "top_keywords": self.jobs["primary_keyword"].value_counts().head(5).to_dict(),
        }
        self.top_companies = [
            {"name": str(c), "job_count": int(k), "percentage": round(k / n * 100, 2)}
            for c, k in companies.head(20).items()
        ]
        labels = {0: "Sin experiencia", 1: "1 año", 2: "2 años", 3: "3 años", 5: "5+ años"}
        exp_counts = self.jobs["exp_years"].value_counts().sort_index()
        self.exp_distribution = [
            {"range": labels.get(int(e), f"{int(e)} años"), "count": int(k), "percentage": round(k / n * 100, 2)}
            for e, k in exp_counts.items()
        ]
        skill_counts = np.asarray(self.skills.sum(axis=0)).ravel()
        top_sk = np.argsort(-skill_counts)[:10]
        self.summary = {
            "total_jobs": n,
            "total_companies": int(companies.size),
            "total_sectors": int(sectors.size),
            "avg_experience": float(self.exp.mean()),
            "sectors": [
                {"sector": str(s), "count": int(k), "percentage": round(k / n * 100, 2)} for s, k in sectors.items()
            ],
            "top_skills": [{"skill": nlp.SKILL_NAMES[i], "count": int(skill_counts[i])} for i in top_sk],
        }


_STOP = {"and", "or", "the", "for", "with", "developer", "engineer", "de", "en", "y", "remote", "job"}


def _snippet(text: str, n: int = 220) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + "…"
