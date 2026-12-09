"""API de JobMatcher (FastAPI).

Mismos endpoints que el notebook 04_API_FastAPI (v2.2) más los del dashboard,
con las respuestas en el formato que espera index.html.
"""
from __future__ import annotations

import io
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pypdf import PdfReader

from . import nlp
from .engine import JobIndex
from .users import UserStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("jobmatcher")

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", BASE_DIR / "artifacts"))
MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "models" / "tfidf_model.json"))
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE_DIR / "data"))
MAX_CV_BYTES = 5 * 1024 * 1024
VERSION = "3.0"

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = time.time()
    state["index"] = JobIndex.load(ARTIFACTS_DIR, MODEL_PATH)
    state["users"] = UserStore(DATA_DIR)
    log.info("Servidor listo en %.1fs", time.time() - t)
    yield
    state.clear()


app = FastAPI(title="JobMatcher API", version=VERSION, lifespan=lifespan)

_origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_origin_regex=os.environ.get("ALLOWED_ORIGIN_REGEX") or None,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def timing(request: Request, call_next):
    t = time.time()
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, response.status_code, (time.time() - t) * 1000)
    return response


def index() -> JobIndex:
    return state["index"]


def users() -> UserStore:
    return state["users"]


def current_email(authorization: Optional[str] = Header(None)) -> Optional[str]:
    if authorization and authorization.startswith("Bearer "):
        return users().verify_token(authorization.split(" ", 1)[1])
    return None


def require_email(email: Optional[str] = Depends(current_email)) -> str:
    if not email:
        raise HTTPException(status_code=401, detail="Sesión no válida o expirada")
    return email


# ------------------------------------------------------------------ models
class CandidateProfile(BaseModel):
    skills: List[str] = Field(default_factory=list)
    years_experience: int = Field(0, ge=0, le=50)
    english_level: int = Field(0, ge=0, le=4)
    sector: str = "Other"


class FullProfile(CandidateProfile):
    education: List[str] = Field(default_factory=list)
    previous_roles: List[str] = Field(default_factory=list)
    certifications: List[str] = Field(default_factory=list)


class CandidateSkills(BaseModel):
    skills: List[str] = Field(default_factory=list)


class AuthPayload(BaseModel):
    email: str
    password: str = Field(min_length=1)


# ------------------------------------------------------------------ health
@app.get("/")
def root():
    return {"status": "online", "service": "JobMatcher API", "version": VERSION, "docs": "/docs"}


@app.get("/api/v1/health")
def health():
    return {"status": "online", "jobs_in_db": len(index().jobs), "version": VERSION}


# ---------------------------------------------------------------- matching
@app.post("/api/v1/recommend-from-profile")
def recommend(candidate: CandidateProfile, top_n: int = Query(10, ge=1, le=50)):
    recs = index().recommend(candidate.model_dump(), top_n=top_n)
    return {"status": "success", "candidate": candidate.model_dump(), "recommendations": recs, "total": len(recs)}


@app.get("/api/v1/search-jobs")
def search(query: str = Query(..., min_length=2), top_n: int = Query(10, ge=1, le=50)):
    results = index().search(query, top_n=top_n)
    return {"status": "success", "query": query, "results": results, "total": len(results)}


@app.get("/api/v1/similar-jobs/{job_id}")
def similar(job_id: str, top_n: int = Query(5, ge=1, le=20)):
    results = index().similar(job_id, top_n=top_n)
    if results is None:
        raise HTTPException(status_code=404, detail="Empleo no encontrado")
    return {"status": "success", "reference_job_id": job_id, "similar_jobs": results, "total": len(results)}


@app.get("/api/v1/job-details/{job_id}")
def job_details(job_id: str):
    job = index().job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Empleo no encontrado")
    return {"status": "success", "job": job}


@app.post("/api/v1/job-skill-match/{job_id}")
def job_skill_match(job_id: str, payload: CandidateSkills):
    result = index().skill_match(job_id, payload.skills)
    if result is None:
        raise HTTPException(status_code=404, detail="Empleo no encontrado")
    return {"status": "success", **result}


@app.get("/api/v1/random-job")
def random_job():
    """Un empleo al azar (útil para probar la pestaña de detalles)."""
    jobs = index().jobs
    return {"status": "success", "job_id": str(jobs["id"].sample(1).iloc[0])}


# --------------------------------------------------------------------- CV
@app.post("/api/v1/upload-cv")
async def upload_cv(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Solo se aceptan archivos PDF")
    content = await file.read()
    if len(content) > MAX_CV_BYTES:
        raise HTTPException(status_code=413, detail="El PDF supera los 5 MB")
    try:
        reader = PdfReader(io.BytesIO(content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as e:  # PDF corrupto o cifrado
        raise HTTPException(status_code=400, detail=f"No se pudo leer el PDF: {e}")
    if len(text.strip()) < 50:
        raise HTTPException(status_code=400, detail="No se encontró texto en el PDF (¿es una imagen escaneada?)")
    profile = nlp.parse_cv_text(text)
    return {
        "status": "success",
        "message": "CV procesado",
        "candidate_profile": profile,
        "debug": {"skills_found": len(profile["skills"]), "text_length": len(text)},
    }


# -------------------------------------------------------------- dashboard
@app.get("/api/v1/stats")
def stats():
    return {"status": "success", **index().stats}


@app.get("/api/v1/dashboard/top-companies")
def top_companies(top_n: int = Query(5, ge=1, le=20)):
    companies = index().top_companies[:top_n]
    return {"status": "success", "companies": companies, "total": len(companies)}


@app.get("/api/v1/dashboard/score-distribution")
def score_distribution():
    return {
        "status": "success",
        "distribution": index().exp_distribution,
        "description": "Distribución de empleos por experiencia requerida",
    }


@app.get("/api/v1/dashboard/recommendations-summary")
def recommendations_summary():
    return {"status": "success", "summary": index().summary}


# ------------------------------------------------------------------- auth
def _clean_email(email: str) -> str:
    email = email.strip().lower()
    if "@" not in email or len(email) > 200:
        raise HTTPException(status_code=400, detail="Email inválido")
    return email


@app.post("/api/v1/register")
def register(payload: AuthPayload):
    email = _clean_email(payload.email)
    if not users().register(email, payload.password):
        raise HTTPException(status_code=409, detail="El usuario ya existe")
    return {"status": "success", "token": users().create_token(email), "user": {"email": email, "name": email.split("@")[0]}}


@app.post("/api/v1/login")
def login(payload: AuthPayload):
    email = _clean_email(payload.email)
    ok, created = users().login_or_register(email, payload.password)
    if not ok:
        raise HTTPException(status_code=401, detail="Contraseña incorrecta")
    return {
        "status": "success",
        "token": users().create_token(email),
        "created": created,
        "user": {"email": email, "name": email.split("@")[0], "authenticated": True},
    }


@app.get("/api/v1/me")
def me(email: Optional[str] = Depends(current_email)):
    if not email:
        return {"status": "success", "user": {"email": "guest", "name": "Guest", "authenticated": False}, "profile": None}
    return {
        "status": "success",
        "user": {"email": email, "name": email.split("@")[0], "authenticated": True},
        "profile": users().get_profile(email),
    }


@app.put("/api/v1/profile")
def update_profile(profile: FullProfile, email: str = Depends(require_email)):
    users().save_profile(email, profile.model_dump())
    return {"status": "success", "profile": profile.model_dump()}


@app.post("/api/v1/logout")
def logout():
    return {"status": "success", "message": "Sesión cerrada"}
