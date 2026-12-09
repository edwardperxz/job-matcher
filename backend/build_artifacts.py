"""Construye los artefactos que usa la API a partir del dataset público.

    python build_artifacts.py [--source ruta_o_url.parquet] [--out artifacts] [--max-jobs N]

Pasos (equivalentes a los notebooks 01 y 02, con la extracción de skills corregida):
  1. Descarga el dataset lang-uk/recruitment-dataset-job-descriptions-english (141.897 ofertas).
  2. Convierte experiencia e inglés a números y deriva sector y skills de cada oferta.
  3. Aplica el TF-IDF entrenado (models/tfidf_model.json) a las descripciones.
     El resultado es idéntico a data/models/tfidf_matrix.pkl del Drive.
  4. Guarda artifacts/jobs.parquet y artifacts/tfidf.npz.

Se ejecuta al construir la imagen Docker, así el servidor arranca en segundos.
"""
from __future__ import annotations

import argparse
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from app import nlp  # noqa: E402
from app.engine import load_tfidf  # noqa: E402

DEFAULT_SOURCE = (
    "https://huggingface.co/api/datasets/lang-uk/recruitment-dataset-job-descriptions-english"
    "/parquet/default/train/0.parquet"
)


def read_source(source: str, cache_dir: Path) -> pd.DataFrame:
    if source.startswith("http"):
        cache_dir.mkdir(parents=True, exist_ok=True)
        local = cache_dir / "jobs_source.parquet"
        if not local.exists():
            print(f"⬇️  Descargando {source}")
            urllib.request.urlretrieve(source, local)
        source = str(local)
    if source.endswith(".csv"):
        return pd.read_csv(source)
    return pd.read_parquet(source)


def to_level(col: pd.Series, mapping: dict) -> pd.Series:
    """'3y' -> 3, 'upper' -> 3 (o deja el número si ya viene numérico, como en jobs_features.csv)."""
    if pd.api.types.is_numeric_dtype(col):
        return col.fillna(0).astype(int)
    return col.astype(str).str.strip().str.lower().map(mapping).fillna(0).astype(int)


def build(source: str, out: Path, max_jobs: int | None) -> None:
    t0 = time.time()
    raw = read_source(source, out / ".cache")
    print(f"✅ Dataset: {len(raw):,} filas")

    jobs = pd.DataFrame({
        "id": raw["id"].astype(str),
        "position": raw["Position"].fillna("").astype(str),
        "company": raw["Company Name"].fillna("Unknown").astype(str),
        "description": raw["Long Description"].fillna("").astype(str),
        "primary_keyword": raw["Primary Keyword"].fillna("Other").astype(str),
        "published": raw.get("Published", pd.Series([""] * len(raw))).fillna("").astype(str),
    })

    jobs["exp_years"] = to_level(raw["Exp Years"], nlp.EXP_MAP)
    jobs["english_level"] = to_level(raw["English Level"], nlp.ENGLISH_MAP)

    if max_jobs and len(jobs) > max_jobs:
        jobs = jobs.sample(max_jobs, random_state=42).sort_index()
        print(f"✂️  Muestra de {len(jobs):,} empleos (--max-jobs)")
    jobs = jobs.reset_index(drop=True)

    print("⏳ Extrayendo skills y sector…")
    jobs["sector"] = [nlp.sector_from_keyword(k, p) for k, p in zip(jobs["primary_keyword"], jobs["position"])]
    jobs["skills"] = ["|".join(nlp.extract_skills(p + " " + d)) for p, d in zip(jobs["position"], jobs["description"])]

    print("⏳ Aplicando TF-IDF entrenado…")
    vec = load_tfidf(HERE / "models" / "tfidf_model.json")
    tfidf = vec.transform(jobs["description"]).astype(np.float32).tocsr()

    out.mkdir(parents=True, exist_ok=True)
    jobs.to_parquet(out / "jobs.parquet", index=False)
    sp.save_npz(out / "tfidf.npz", tfidf)

    with_skills = (jobs["skills"] != "").mean() * 100
    print(f"✅ Artefactos en {out} ({time.time() - t0:.0f}s)")
    print(f"   empleos: {len(jobs):,} | con skills: {with_skills:.1f}% | tfidf: {tfidf.shape}")
    print("   sectores:", jobs["sector"].value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=DEFAULT_SOURCE, help="URL o ruta a .parquet/.csv del dataset original")
    ap.add_argument("--out", default=str(HERE / "artifacts"))
    ap.add_argument("--max-jobs", type=int, default=None, help="Usar solo una muestra (hosts con poca RAM)")
    args = ap.parse_args()
    build(args.source, Path(args.out), args.max_jobs)
