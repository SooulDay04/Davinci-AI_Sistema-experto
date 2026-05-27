from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from config import get_list_env
from routers.chat import router as chat_router
from routers.auth_facial import router as auth_facial_router

app = FastAPI(
    title="DavinciAI API",
    description="Sistema experto ITSU con autenticacion biometrica facial.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

ALLOWED_ORIGINS = get_list_env(
    "ALLOWED_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173",
)
ALLOWED_ORIGIN_REGEX = r"^https://.*\.vercel\.app$"

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_origin_regex=ALLOWED_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)
app.include_router(auth_facial_router)


@app.get("/", tags=["Status"])
def raiz():
    return {
        "app": "DavinciAI API",
        "version": "2.0.0",
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["Status"])
def health():
    return {"status": "ok"}
