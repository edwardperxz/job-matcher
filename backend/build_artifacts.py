"""Construye los artefactos que usa la API a partir del dataset público.

    python build_artifacts.py [--source ruta_o_url.parquet] [--out artifacts] [--max-jobs N]

Pasos (equivalentes a los notebooks 01 y 02, con la extracción de skills corregida):
  1. Descarga el dataset lang-uk/recruitment-dataset-job-descriptions-english (141.897 ofertas).
  2. Convierte experiencia e inglés a números y deriva sector y skills de cada oferta.
  3. Aplica el TF-IDF entrenado (models/tfidf_model.json) a las descripciones.
     El resultado es idéntico a data/models/tfidf_matrix.pkl del Drive.
  4. Guarda artifacts/jobs.json, artifacts/tfidf.npz y artifacts/details.sqlite.

Procesa el dataset por lotes para gastar poca RAM. Se ejecuta al construir el
servicio, así el servidor arranca en segundos.
"""
from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from app import nlp  # noqa: E402
from app.engine import load_tfidf, snippet  # noqa: E402

DEFAULT_SOURCE = (
    "https://huggingface.co/api/datasets/lang-uk/recruitment-dataset-job-descriptions-english"
    "/parquet/default/train/0.parquet"
)
COLUMNS = ["id", "Position", "Company Name", "Long Description", "Primary Keyword", "Published", "Exp Years", "English Level"]
BATCH_ROWS = 5_000


def local_source(source: str, cache_dir: Path) -> str:
    if source.startswith("http"):
        cache_dir.mkdir(parents=True, exist_ok=True)
        local = cache_dir / "jobs_source.parquet"
        if not local.exists():
            print(f"⬇️  Descargando {source}")
            urllib.request.urlretrieve(source, local)
        return str(local)
    return source


def to_level(value, mapping: dict) -> int:
    """'3y' -> 3, 'upper' -> 3 (o el número tal cual si ya viene numérico)."""
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        return int(value) if value == value else 0
    v = str(value).strip().lower()
    return int(v) if v.isdigit() else mapping.get(v, 0)


class Coder:
    """Convierte valores repetidos (empresa, sector…) en códigos enteros."""

    def __init__(self):
        self.values: list[str] = []
        self.index: dict[str, int] = {}
        self.codes: list[int] = []

    def add(self, value: str) -> None:
        code = self.index.get(value)
        if code is None:
            code = self.index[value] = len(self.values)
            self.values.append(value)
        self.codes.append(code)

    def to_json(self) -> dict:
        return {"values": self.values, "codes": self.codes}


def build(source: str, out: Path, max_jobs: int | None) -> None:
    t0 = time.time()
    path = local_source(source, out / ".cache")
    parquet = pq.ParquetFile(path)
    total = parquet.metadata.num_rows
    keep_prob = min(1.0, max_jobs / total) if max_jobs else 1.0
    rng = random.Random(42)
    print(f"✅ Dataset: {total:,} filas" + (f" (muestra de ~{max_jobs:,})" if max_jobs else ""))

    out.mkdir(parents=True, exist_ok=True)
    vec = load_tfidf(HERE / "models" / "tfidf_model.json")
    db_path = out / "details.sqlite"
    db_path.unlink(missing_ok=True)
    db = sqlite3.connect(db_path)
    # Los textos largos van a SQLite y la API los lee solo para los empleos que muestra.
    db.execute("CREATE TABLE details (id TEXT PRIMARY KEY, description TEXT, snippet TEXT, published TEXT)")

    ids, positions, skills, exp, english = [], [], [], [], []
    company, keyword, sector = Coder(), Coder(), Coder()
    tfidf_parts = []

    print("⏳ Extrayendo skills, sector y TF-IDF por lotes…")
    for batch in parquet.iter_batches(batch_size=BATCH_ROWS, columns=COLUMNS):
        cols = batch.to_pydict()
        rows = range(batch.num_rows)
        if keep_prob < 1.0:
            rows = [r for r in rows if rng.random() < keep_prob]
        descriptions, details = [], []
        for r in rows:
            jid = str(cols["id"][r])
            pos = cols["Position"][r] or ""
            desc = cols["Long Description"][r] or ""
            kw = cols["Primary Keyword"][r] or "Other"
            ids.append(jid)
            positions.append(pos)
            skills.append("|".join(nlp.extract_skills(pos + " " + desc)))
            exp.append(to_level(cols["Exp Years"][r], nlp.EXP_MAP))
            english.append(to_level(cols["English Level"][r], nlp.ENGLISH_MAP))
            company.add(cols["Company Name"][r] or "Unknown")
            keyword.add(kw)
            sector.add(nlp.sector_from_keyword(kw, pos))
            descriptions.append(desc)
            details.append((jid, desc, snippet(desc), str(cols["Published"][r] or "")))
        if descriptions:
            tfidf_parts.append(vec.transform(descriptions))
            db.executemany("INSERT OR REPLACE INTO details VALUES (?, ?, ?, ?)", details)
        print(f"   {len(ids):,} empleos procesados", end="\r", flush=True)
    db.commit()
    db.close()
    print()

    tfidf = sp.vstack(tfidf_parts, format="csr").astype(np.float32)
    sp.save_npz(out / "tfidf.npz", tfidf)
    payload = {
        "id": ids,
        "position": positions,
        "skills": skills,
        "exp_years": exp,
        "english_level": english,
        "company": company.to_json(),
        "primary_keyword": keyword.to_json(),
        "sector": sector.to_json(),
    }
    with open(out / "jobs.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    with_skills = sum(1 for s in skills if s) / len(skills) * 100
    sectors = Counter(sector.values[c] for c in sector.codes)
    print(f"✅ Artefactos en {out} ({time.time() - t0:.0f}s)")
    print(f"   empleos: {len(ids):,} | con skills: {with_skills:.1f}% | tfidf: {tfidf.shape}")
    print("   sectores:", dict(sectors.most_common()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=DEFAULT_SOURCE, help="URL o ruta al .parquet del dataset original")
    ap.add_argument("--out", default=str(HERE / "artifacts"))
    ap.add_argument("--max-jobs", type=int, default=None, help="Usar solo una muestra (hosts con poca RAM)")
    args = ap.parse_args()
    build(args.source, Path(args.out), args.max_jobs)
