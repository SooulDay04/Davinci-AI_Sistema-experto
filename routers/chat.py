# backend/routers/chat.py
# ============================================================
# DavinciAI — Router del Asistente Virtual (Chat RAG)
#
# Responsabilidad: recibir peticiones HTTP del frontend React,
# delegar la lógica a services/ia_texto.py y devolver la respuesta.
# No contiene inteligencia propia; solo orquesta entrada/salida.
#
# Endpoint expuesto:
#   POST /api/v1/chat
# ============================================================

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel
from typing import List

from services.ia_texto import responder   # único import del servicio de IA


# ============================================================
# ESQUEMAS PYDANTIC
# ============================================================

class MensajeHistorial(BaseModel):
    """Representa un turno previo de la conversación (por si el frontend lo envía)."""
    role:    str
    content: str

    class Config:
        extra = "ignore"   # ignora campos extras sin lanzar error


class ChatRequest(BaseModel):
    pregunta:  str
    historial: List[MensajeHistorial] = []

    class Config:
        extra = "ignore"


class ChatResponse(BaseModel):
    respuesta: str
    fuentes:   List[str] = []


# ============================================================
# ROUTER
# ============================================================

router = APIRouter(
    prefix="/api/v1",
    tags=["Chat RAG"],
)


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Consulta al asistente virtual del ITSU",
    description=(
        "Recibe la pregunta del usuario, la procesa con el pipeline RAG "
        "(embeddings + búsqueda vectorial en Supabase) y devuelve una "
        "respuesta junto con las fuentes documentales utilizadas."
    ),
)
def chat(request: ChatRequest) -> ChatResponse:
    """
    Endpoint principal del chat.
    El historial se recibe pero no se usa en la versión actual del RAG;
    está disponible para futuras mejoras de contexto multi-turno.
    """
    if not request.pregunta.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="La pregunta no puede estar vacía.",
        )

    texto, fuentes = responder(request.pregunta)
    return ChatResponse(respuesta=texto, fuentes=fuentes)