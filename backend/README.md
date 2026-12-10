# JobMatcher API

Backend de JobMatcher Pro (FastAPI). Es el código de los notebooks de Colab
(`02_Feature_Engineering`, `03_Modelo_Recomendacion`, `04_API_FastAPI`) convertido en
un servicio que se puede desplegar en cualquier sitio, sin Google Drive ni ngrok.

- **Datos:** 141.897 ofertas del dataset público
  [`lang-uk/recruitment-dataset-job-descriptions-english`](https://huggingface.co/datasets/lang-uk/recruitment-dataset-job-descriptions-english),
  el mismo que usaron los notebooks.
- **Modelo:** el TF-IDF entrenado en `02_Feature_Engineering`, exportado a
  `models/tfidf_model.json` (vocabulario + IDF). La matriz que genera es idéntica a
  `tfidf_matrix.pkl`.
- **Matching:** skills 40 + experiencia 30 + inglés 20 + sector 10, vectorizado con
  numpy (~35 ms sobre todos los empleos). El TF-IDF desempata entre empleos con el mismo score.
- **Memoria:** ~260 MB en ejecución (los textos largos se leen de SQLite solo al mostrarlos).

## Ejecutar en local

```bash
pip install -r requirements.txt
python build_artifacts.py          # descarga el dataset y crea artifacts/ (~1,5 min, ~600 MB de RAM)
uvicorn app.main:app --port 8000   # http://localhost:8000/docs
```

## Variables de entorno

| Variable | Para qué |
|---|---|
| `JWT_SECRET` | Secreto para firmar los tokens de sesión. Si no se define, se genera uno en `DATA_DIR`. |
| `ALLOWED_ORIGINS` | Orígenes permitidos por CORS, separados por comas (por defecto `*`). |
| `ALLOWED_ORIGIN_REGEX` | Alternativa con regex, p. ej. `https://.*\.vercel\.app`. |
| `DATA_DIR` | Dónde se guarda `users.db`. Con disco efímero (plan gratuito) los usuarios se borran al reiniciar. |

## Endpoints

`GET /api/v1/health`, `POST /api/v1/recommend-from-profile`, `GET /api/v1/search-jobs`,
`GET /api/v1/similar-jobs/{id}`, `GET /api/v1/job-details/{id}`, `POST /api/v1/job-skill-match/{id}`,
`POST /api/v1/upload-cv`, `GET /api/v1/stats`, `GET /api/v1/dashboard/*`,
`POST /api/v1/login`, `POST /api/v1/register`, `GET /api/v1/me`, `PUT /api/v1/profile`.
Documentación interactiva en `/docs`.
