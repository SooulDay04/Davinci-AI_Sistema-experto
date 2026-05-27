# backend/routers/auth_facial.py
# ============================================================
# DavinciAI — Router de Autenticación Biométrica Facial
#
# Endpoints:
#   POST /api/v1/auth/registro-facial  → Crea usuario con encoding facial
#   POST /api/v1/auth/login-facial     → Valida rostro contra el guardado en BD
# ============================================================

import hashlib
import os
import secrets
import uuid
from datetime import datetime, timedelta

import requests
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, EmailStr, Field

from config import get_required_env
from services.ia_vision import FaceVisionService
from services.auth_service import AuthService

# ── Config Supabase ─────────────────────────────────────────
SUPABASE_URL = get_required_env("SUPABASE_URL")
SUPABASE_KEY = get_required_env("SUPABASE_KEY")
STORAGE_BUCKET = "face-identities"

HEADERS_DB = {
    "apikey":        SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type":  "application/json",
    "Prefer":        "return=representation",  # Devuelve el registro insertado
}

HEADERS_STORAGE = {
    "apikey":        SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
}

# ── Singleton del servicio de IA ────────────────────────────
vision = FaceVisionService()
auth_service = AuthService(SUPABASE_URL, SUPABASE_KEY)

# ── Router ──────────────────────────────────────────────────
router = APIRouter(prefix="/api/v1/auth", tags=["Autenticación Facial"])


# ============================================================
# MODELOS PYDANTIC
# ============================================================

class RegistroRequest(BaseModel):
    nombre:   str       = Field(..., min_length=2, max_length=100)
    correo:   EmailStr
    password: str       = Field(..., min_length=6)
    foto_b64: str       = Field(..., description="Imagen de la cámara en Base64")


class LoginRequest(BaseModel):
    correo:   EmailStr
    foto_b64: str = Field(..., description="Imagen de la cámara en Base64")


class LoginClasicoRequest(BaseModel):
    correo:   EmailStr
    password: str = Field(..., min_length=6)


class AuthResponse(BaseModel):
    mensaje:  str
    usuario:  dict
    token:    str       # Placeholder: reemplazar por JWT real (python-jose)


# ============================================================
# HELPERS INTERNOS
# ============================================================

def _hash_password(password: str) -> str:
    """
    Hash SHA-256 simple para demo.
    En producción usar: passlib[bcrypt] → CryptContext.hash(password)
    """
    return hashlib.sha256(password.encode()).hexdigest()


def _generar_token(correo: str) -> str:
    """
    Token de sesión placeholder.
    Reemplazar con: python-jose para JWT firmado.
    """
    return secrets.token_hex(32)


def _subir_foto_storage(foto_bytes: bytes, nombre_archivo: str) -> str:
    """
    Sube los bytes de la foto al bucket 'face-identities' en Supabase Storage.
    Devuelve la URL pública (o firmada) del archivo.

    Args:
        foto_bytes: Bytes crudos de la imagen JPEG/PNG.
        nombre_archivo: Ej. "usr_<uuid>.jpg"

    Returns:
        URL del archivo en Storage.
    """
    url = f"{SUPABASE_URL}/storage/v1/object/{STORAGE_BUCKET}/{nombre_archivo}"
    headers = {
        **HEADERS_STORAGE,
        "Content-Type": "image/jpeg",
        "x-upsert": "false",
    }
    resp = requests.post(url, headers=headers, data=foto_bytes, timeout=15)

    if resp.status_code not in (200, 201):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Error subiendo foto a Storage: {resp.text}",
        )

    # URL pública (solo funciona si el bucket es público)
    foto_url = f"{SUPABASE_URL}/storage/v1/object/public/{STORAGE_BUCKET}/{nombre_archivo}"
    return foto_url


def _insertar_usuario(payload: dict) -> dict:
    """Inserta un registro en la tabla usuarios y devuelve el objeto creado."""
    url = f"{SUPABASE_URL}/rest/v1/usuarios"
    resp = requests.post(url, headers=HEADERS_DB, json=payload, timeout=10)

    if resp.status_code not in (200, 201):
        # Posible violación de unique en correo
        if "duplicate" in resp.text.lower() or "unique" in resp.text.lower():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Ya existe una cuenta con ese correo.",
            )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Error guardando usuario: {resp.text}",
        )

    data = resp.json()
    return data[0] if isinstance(data, list) else data


def _buscar_usuario_por_correo(correo: str) -> dict | None:
    """Busca un usuario en la BD por su correo. Devuelve None si no existe."""
    url = f"{SUPABASE_URL}/rest/v1/usuarios"
    params = {
        "correo": f"eq.{correo}",
        "select": "id,nombre,correo,face_encoding,foto_url",
        "limit":  "1",
    }
    resp = requests.get(url, headers=HEADERS_DB, params=params, timeout=10)

    if resp.status_code != 200:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Error consultando BD: {resp.text}",
        )

    resultados = resp.json()
    return resultados[0] if resultados else None


# ============================================================
# ENDPOINT: REGISTRO FACIAL
# ============================================================

@router.post(
    "/registro-facial",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Registra un nuevo usuario con encoding facial",
)
def registro_facial(req: RegistroRequest):
    """
    Flujo completo de registro:
    1. Extrae el encoding del rostro desde la foto Base64.
    2. Sube la foto al Storage de Supabase.
    3. Guarda nombre, correo, password_hash, face_encoding y foto_url en la BD.
    4. Devuelve el usuario creado y un token de sesión.
    """

    # 1️⃣ Extraer encoding facial (lanza ValueError si no hay rostro)
    try:
        encoding = vision.obtener_encoding(req.foto_b64)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))

    # 2️⃣ Subir foto al Storage
    nombre_archivo = f"usr_{uuid.uuid4().hex}.jpg"
    foto_bytes = vision.base64_a_bytes(req.foto_b64)
    foto_url = _subir_foto_storage(foto_bytes, nombre_archivo)

    # 3️⃣ Insertar en BD
    usuario_db = _insertar_usuario({
        "nombre":        req.nombre,
        "correo":        req.correo,
        "password_hash": _hash_password(req.password),
        "face_encoding": encoding,   # JSONB acepta lista Python directamente
        "foto_url":      foto_url,
    })

    # 4️⃣ Responder
    return AuthResponse(
    mensaje="Registro exitoso. ¡Bienvenido a DavinciAI!",
    usuario={
        "id":      usuario_db.get("id"),
        "nombre":  usuario_db.get("nombre"),
        "correo":  usuario_db.get("correo"),
        "foto_url": usuario_db.get("foto_url"),
    },
    token=_generar_token(req.correo),
)


@router.post(
    "/login-clasico",
    response_model=AuthResponse,
    status_code=status.HTTP_200_OK,
    summary="Autentica a un usuario con correo y contraseña",
)
def login_clasico(req: LoginClasicoRequest):
    """
    Flujo de login clásico:
    1. Busca al usuario por correo.
    2. Comprueba que la contraseña coincide con el hash guardado.
    3. Devuelve un token de sesión.
    """

    usuario = auth_service.verificar_credenciales(req.correo, req.password)
    if not usuario:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Correo o contraseña incorrectos.",
        )

    return AuthResponse(
        mensaje="Inicio de sesión correcto.",
        usuario={
            "id":      usuario.get("id"),
            "nombre":  usuario.get("nombre"),
            "correo":  usuario.get("correo"),
            "foto_url": usuario.get("foto_url"),
        },
        token=_generar_token(req.correo),
    )


# ============================================================
# ENDPOINT: LOGIN FACIAL
# ============================================================

@router.post(
    "/login-facial",
    response_model=AuthResponse,
    status_code=status.HTTP_200_OK,
    summary="Autentica a un usuario comparando su rostro con el encoding guardado",
)
def login_facial(req: LoginRequest):
    """
    Flujo de login biométrico:
    1. Busca al usuario por correo.
    2. Extrae el encoding de la foto capturada en tiempo real.
    3. Compara con el encoding guardado en BD.
    4. Si coinciden (dentro de la tolerancia), devuelve token de sesión.
    """

    # 1️⃣ Buscar usuario en BD
    usuario = _buscar_usuario_por_correo(req.correo)
    if not usuario:
        # No revelar si el correo existe (seguridad)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Credenciales incorrectas o rostro no reconocido.",
        )

    if not usuario.get("face_encoding"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Este usuario no tiene un rostro registrado.",
        )

    # 2️⃣ Extraer encoding de la foto nueva
    try:
        encoding_nuevo = vision.obtener_encoding(req.foto_b64)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc))

    # 3️⃣ Comparar encodings
    encoding_guardado = usuario["face_encoding"]  # Ya es lista (viene de JSONB)
    coincide, distancia = vision.comparar_encodings(encoding_guardado, encoding_nuevo)

    if not coincide:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=(
                f"Rostro no reconocido (distancia={distancia:.3f}). "
                "Intenta con mejor iluminación."
            ),
        )

    # 4️⃣ Login exitoso
    return AuthResponse(
    mensaje="Autenticación facial exitosa. ¡Bienvenido!",
    usuario={
        "id":      usuario.get("id"),
        "nombre":  usuario.get("nombre"),
        "correo":  usuario.get("correo"),
        "foto_url": usuario.get("foto_url"),
    },
    token=_generar_token(req.correo),
)

