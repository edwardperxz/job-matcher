"""Extracción de información de texto (ofertas de empleo y CVs).

Se usa igual para los empleos (al construir los artefactos) y para los CVs
(en /upload-cv), así las skills de ambos lados usan el mismo vocabulario.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date

# ---------------------------------------------------------------------------
# Vocabulario de skills: nombre canónico -> variantes que lo detectan
# (basado en el diccionario de la v2.2 del notebook, ampliado)
# ---------------------------------------------------------------------------
SKILLS: dict[str, list[str]] = {
    "python": ["python"],
    "java": ["java", "jvm"],
    "javascript": ["javascript", "js", "ecmascript", "es6"],
    "typescript": ["typescript"],
    "node.js": ["node.js", "nodejs", "node js", "express.js", "expressjs", "nestjs"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp"],
    ".net": [".net", "dotnet", "asp.net"],
    "php": ["php", "laravel", "symfony"],
    "ruby": ["ruby", "ruby on rails", "rails"],
    "golang": ["golang", "go developer", "go lang"],
    "rust": ["rust"],
    "scala": ["scala"],
    "kotlin": ["kotlin"],
    "swift": ["swift"],
    "react": ["react", "reactjs", "react.js", "redux", "next.js", "nextjs"],
    "react native": ["react native"],
    "angular": ["angular", "angularjs"],
    "vue": ["vue", "vuejs", "vue.js", "nuxt"],
    "html": ["html", "html5"],
    "css": ["css", "css3", "sass", "scss", "tailwind"],
    "android": ["android"],
    "ios": ["ios"],
    "flutter": ["flutter", "dart"],
    "unity": ["unity", "unity3d"],
    "spring": ["spring", "spring boot"],
    "django": ["django"],
    "flask": ["flask"],
    "fastapi": ["fastapi"],
    "sql": ["sql", "mysql", "postgres", "postgresql", "ms sql", "mssql", "t-sql", "oracle db", "pl/sql"],
    "mongodb": ["mongodb", "mongo"],
    "redis": ["redis"],
    "elasticsearch": ["elasticsearch", "elastic search"],
    "kafka": ["kafka"],
    "rabbitmq": ["rabbitmq"],
    "graphql": ["graphql"],
    "rest api": ["rest api", "restful", "rest"],
    "microservices": ["microservices", "microservice"],
    "docker": ["docker"],
    "kubernetes": ["kubernetes", "k8s"],
    "aws": ["aws", "amazon web services"],
    "azure": ["azure"],
    "gcp": ["gcp", "google cloud"],
    "terraform": ["terraform"],
    "ansible": ["ansible"],
    "jenkins": ["jenkins"],
    "ci/cd": ["ci/cd", "ci cd", "continuous integration", "gitlab ci", "github actions"],
    "linux": ["linux", "unix", "bash"],
    "git": ["git", "github", "gitlab", "bitbucket"],
    "machine learning": ["machine learning", "ml", "deep learning", "pytorch", "tensorflow", "scikit-learn", "nlp"],
    "data science": ["data science", "data scientist"],
    "data analysis": ["data analysis", "data analyst", "analytics", "pandas"],
    "data engineering": ["data engineer", "data engineering", "etl", "airflow", "spark", "hadoop", "dbt"],
    "power bi": ["power bi", "powerbi"],
    "tableau": ["tableau"],
    "excel": ["excel", "google sheets"],
    "qa": ["qa", "quality assurance", "manual testing", "test cases"],
    "test automation": ["test automation", "automation testing", "selenium", "cypress", "playwright", "appium"],
    "testing": ["testing", "unit testing", "unittest", "pytest", "jest", "junit"],
    "security": ["security", "cybersecurity", "penetration testing", "pentest", "owasp"],
    "blockchain": ["blockchain", "solidity", "web3", "smart contracts"],
    "salesforce": ["salesforce"],
    "sap": ["sap"],
    "figma": ["figma", "sketch", "adobe xd"],
    "ui/ux": ["ui/ux", "ux", "ui", "user experience", "user interface"],
    "photoshop": ["photoshop", "illustrator", "adobe creative"],
    "seo": ["seo", "sem", "google ads", "ppc"],
    "marketing": ["marketing", "smm", "content marketing", "digital marketing"],
    "sales": ["sales", "b2b sales", "lead generation", "cold calling", "crm"],
    "recruiting": ["recruiting", "recruitment", "sourcing", "talent acquisition"],
    "project management": ["project management", "project manager", "jira", "pmp"],
    "agile": ["agile", "kanban"],
    "scrum": ["scrum"],
    "business analysis": ["business analysis", "business analyst", "requirements gathering", "bpmn", "uml"],
    "technical writing": ["technical writing", "technical writer", "documentation"],
    "customer support": ["customer support", "customer service", "help desk", "helpdesk"],
    "oop": ["oop", "object oriented", "object-oriented"],
    "design patterns": ["design patterns", "solid"],
    "leadership": ["leadership", "team lead", "mentoring"],
    "communication": ["communication", "communication skills"],
    "teamwork": ["teamwork", "team player"],
    "problem solving": ["problem solving", "problem-solving"],
}


def normalize_text(txt) -> str:
    """Minúsculas y sin tildes."""
    if not isinstance(txt, str):
        txt = "" if txt is None else str(txt)
    txt = unicodedata.normalize("NFD", txt.lower())
    return "".join(ch for ch in txt if unicodedata.category(ch) != "Mn")


def _build_skill_regex() -> tuple[re.Pattern, dict[str, str]]:
    variant_to_skill: dict[str, str] = {}
    for skill, variants in SKILLS.items():
        for v in variants:
            variant_to_skill[normalize_text(v)] = skill
    # Variantes largas primero para que "react native" gane a "react"
    alternation = "|".join(re.escape(v) for v in sorted(variant_to_skill, key=len, reverse=True))
    # Límites "a mano" para soportar c++, c#, .net, ci/cd...
    pattern = re.compile(r"(?<![a-z0-9+#])(" + alternation + r")(?![a-z0-9+#])")
    return pattern, variant_to_skill


_SKILL_RE, _VARIANT_TO_SKILL = _build_skill_regex()
SKILL_NAMES: list[str] = list(SKILLS.keys())


def extract_skills(text) -> list[str]:
    """Devuelve las skills canónicas que aparecen en el texto (ordenadas)."""
    t = normalize_text(text)
    return sorted({_VARIANT_TO_SKILL[m] for m in _SKILL_RE.findall(t)})


def normalize_skill(skill: str) -> str:
    """Lleva una skill escrita por el usuario ("Node", "ReactJS") a su nombre canónico."""
    s = normalize_text(skill).strip()
    if s in _VARIANT_TO_SKILL:
        return _VARIANT_TO_SKILL[s]
    found = extract_skills(s)
    return found[0] if len(found) == 1 else s


# ---------------------------------------------------------------------------
# Sectores (mismo vocabulario que el <select> del frontend)
# ---------------------------------------------------------------------------
SECTORS = [
    "Backend", "Frontend", "Full Stack", "Mobile", "DevOps", "Data", "QA",
    "Security", "GameDev", "Management", "Design", "Marketing", "Sales", "HR",
    "Support", "Other",
]

_KEYWORD_TO_SECTOR = {
    "java": "Backend", ".net": "Backend", "node.js": "Backend", "php": "Backend",
    "python": "Backend", "ruby": "Backend", "golang": "Backend", "scala": "Backend",
    "rust": "Backend", "c++": "Backend",
    "javascript": "Frontend", "react": "Frontend",
    "android": "Mobile", "ios": "Mobile", "flutter": "Mobile",
    "devops": "DevOps", "sysadmin": "DevOps",
    "data science": "Data", "data engineer": "Data", "data analyst": "Data", "sql": "Data",
    "qa": "QA", "qa automation": "QA",
    "security": "Security",
    "unity": "GameDev",
    "project manager": "Management", "product manager": "Management", "lead": "Management",
    "scrum master": "Management", "business analyst": "Management", "product owner": "Management",
    "design": "Design", "artist": "Design",
    "marketing": "Marketing", "seo": "Marketing", "lead generation": "Marketing",
    "sales": "Sales", "salesforce": "Sales",
    "hr": "HR", "recruiter": "HR",
    "support": "Support", "technical writing": "Support",
}

_FULLSTACK_RE = re.compile(r"full[\s-]?stack")


def sector_from_keyword(primary_keyword, position) -> str:
    """Sector de una oferta a partir de su 'Primary Keyword' (y el título)."""
    pos = normalize_text(position)
    if _FULLSTACK_RE.search(pos):
        return "Full Stack"
    kw = normalize_text(primary_keyword).strip()
    sector = _KEYWORD_TO_SECTOR.get(kw, "Other")
    if sector == "Frontend" and re.search(r"\bnode|backend|back-end\b", pos):
        return "Backend"
    return sector


_SECTOR_SKILLS = {
    "Backend": {"python", "java", "c#", ".net", "php", "ruby", "golang", "node.js", "django", "flask",
                "fastapi", "spring", "sql", "microservices", "rest api", "scala", "rust", "c++"},
    "Frontend": {"react", "angular", "vue", "html", "css", "javascript", "typescript"},
    "Mobile": {"android", "ios", "flutter", "swift", "kotlin", "react native"},
    "DevOps": {"docker", "kubernetes", "aws", "azure", "gcp", "terraform", "ansible", "jenkins", "ci/cd", "linux"},
    "Data": {"machine learning", "data science", "data analysis", "data engineering", "power bi", "tableau"},
    "QA": {"qa", "test automation", "testing"},
    "Security": {"security"},
    "GameDev": {"unity"},
    "Management": {"project management", "scrum", "agile", "business analysis", "leadership"},
    "Design": {"figma", "ui/ux", "photoshop"},
    "Marketing": {"marketing", "seo"},
    "Sales": {"sales", "salesforce"},
    "HR": {"recruiting"},
    "Support": {"customer support", "technical writing"},
}


def detect_sector(skills: list[str], text: str = "") -> str:
    """Sector más probable de un candidato a partir de sus skills."""
    skill_set = set(skills)
    scores = {s: len(skill_set & v) for s, v in _SECTOR_SKILLS.items()}
    if scores["Backend"] >= 2 and scores["Frontend"] >= 2:
        return "Full Stack"
    if _FULLSTACK_RE.search(normalize_text(text)):
        return "Full Stack"
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "Other"


# ---------------------------------------------------------------------------
# Experiencia e inglés
# ---------------------------------------------------------------------------
EXP_MAP = {"no_exp": 0, "1y": 1, "2y": 2, "3y": 3, "5y": 5}
# 0 sin inglés, 1 básico, 2 intermedio, 3 avanzado, 4 fluido (escala del frontend)
ENGLISH_MAP = {"no_english": 0, "basic": 1, "pre": 1, "intermediate": 2, "upper": 3, "fluent": 4}


def extract_experience_years(text) -> int:
    t = normalize_text(text)
    patterns = [
        r"(\d{1,2})\+?\s*(?:anos?|years?|yrs?)\s*(?:de\s*|of\s*)?(?:experiencia|experience)",
        r"(?:experiencia|experience)\s*:?\s*(\d{1,2})\+?\s*(?:anos?|years?)",
        r"(\d{1,2})\+?\s*(?:anos?|years?)\b",
    ]
    for p in patterns:
        m = re.search(p, t)
        if m:
            years = int(m.group(1))
            if 0 <= years <= 50:
                return min(years, 20)
    # Plan B: sumar rangos de fechas "2019 - 2023", "2021 - presente"
    current = date.today().year
    total = 0
    for start, end in re.findall(r"((?:19|20)\d{2})\s*[-–—]\s*((?:19|20)\d{2}|presente?|present|actual|current|now|hoy)", t):
        end_year = int(end) if end[:2] in ("19", "20") else current
        total += max(0, end_year - int(start))
    return min(total, 20)


def detect_english_level(text) -> int:
    t = normalize_text(text)
    explicit = [
        (4, r"\b(native|fluent|bilingual|nativo|fluido|bilingue|c2|c1|proficient)\b"),
        (3, r"\b(advanced|upper[\s-]?intermediate|avanzado|b2)\b"),
        (2, r"\b(intermediate|intermedio|b1)\b"),
        (1, r"\b(basic|elementary|beginner|basico|a1|a2|pre[\s-]?intermediate)\b"),
    ]
    if re.search(r"\b(english|ingles)\b", t):
        for level, pattern in explicit:
            if re.search(pattern, t):
                return level
    # Heurística de la v2.2: si el CV está escrito en inglés, al menos nivel 3
    en = len(re.findall(r"\b(?:and|the|for|with|from|to|in|on|at|is|are)\b", t))
    es = len(re.findall(r"\b(?:y|el|la|de|con|en|por|para|los|las)\b", t))
    if en > es * 2:
        return 3
    if en > es:
        return 2
    return 1


# ---------------------------------------------------------------------------
# Campos extra del CV (portados del notebook)
# ---------------------------------------------------------------------------
_ROLE_TITLES = [
    "software engineer", "developer", "desarrollador", "architect", "arquitecto", "data scientist",
    "data engineer", "data analyst", "analista", "project manager", "product manager", "team lead",
    "tech lead", "director", "head of", "consultant", "consultor", "qa engineer", "devops engineer",
    "frontend developer", "backend developer", "fullstack developer", "full stack developer",
    "mobile developer", "machine learning engineer", "business analyst", "marketing manager",
    "sales manager", "hr manager", "recruiter", "reclutador", "accountant", "contador",
    "customer support", "ui/ux designer", "graphic designer", "disenador", "technical writer",
    "sysadmin", "network engineer", "security analyst", "solution architect", "scrum master",
    "ingeniero", "engineer",
]

_CERTS = [
    "pmp", "csm", "psm", "aws certified", "azure certified", "google cloud certified", "ccna",
    "cisa", "cissp", "oscp", "itil", "comptia", "certified scrum master", "prince2", "six sigma",
    "microsoft certified", "oracle certified", "red hat certified", "istqb", "toefl", "ielts",
]


def extract_education(text) -> list[str]:
    t = normalize_text(text)
    found = []
    for deg in re.findall(r"\b(bachelor|master|phd|doctorate|licenciatura|ingenieria|maestria|doctorado|tecnico|mba)\b", t):
        found.append(deg.title() if deg not in ("phd", "mba") else deg.upper())
    for name in re.findall(r"universidad\s+(?:de\s+|del\s+|nacional\s+)?([a-z]+(?:\s+[a-z]+){0,3})", t):
        found.append("Universidad " + name.strip().title())
    for name, kind in re.findall(r"\b([a-z]+(?:\s+[a-z]+){0,2})\s+(university|college|institute)\b", t):
        found.append(f"{name.strip().title()} {kind.title()}")
    return sorted(set(found))[:8]


def extract_previous_roles(text) -> list[str]:
    t = normalize_text(text)
    roles = [r.title() for r in _ROLE_TITLES if re.search(r"\b" + re.escape(r) + r"\b", t)]
    return roles[:8]


def extract_certifications(text) -> list[str]:
    t = normalize_text(text)
    certs = [c.upper() if len(c) <= 6 else c.title() for c in _CERTS if re.search(r"\b" + re.escape(c) + r"\b", t)]
    return certs


def parse_cv_text(text: str) -> dict:
    skills = extract_skills(text)
    return {
        "skills": skills,
        "years_experience": extract_experience_years(text),
        "english_level": detect_english_level(text),
        "sector": detect_sector(skills, text),
        "education": extract_education(text),
        "previous_roles": extract_previous_roles(text),
        "certifications": extract_certifications(text),
    }
