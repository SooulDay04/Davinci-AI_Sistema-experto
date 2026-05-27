import hashlib
import os

import requests
from fastapi import HTTPException, status


class AuthService:
    def __init__(self, supabase_url: str, supabase_key: str):
        self.supabase_url = supabase_url
        self.headers_db = {
            "apikey":        supabase_key,
            "Authorization": f"Bearer {supabase_key}",
            "Content-Type":  "application/json",
        }

    def _hash_password(self, password: str) -> str:
        return hashlib.sha256(password.encode()).hexdigest()

    def buscar_usuario_por_correo(self, correo: str, select: str) -> dict | None:
        url = f"{self.supabase_url}/rest/v1/usuarios"
        params = {
            "correo": f"eq.{correo}",
            "select": select,
            "limit":  "1",
        }
        resp = requests.get(url, headers=self.headers_db, params=params, timeout=10)

        if resp.status_code != 200:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Error consultando BD: {resp.text}",
            )

        resultados = resp.json()
        return resultados[0] if resultados else None

    def verificar_credenciales(self, correo: str, password: str) -> dict | None:
        usuario = self.buscar_usuario_por_correo(
            correo,
            select="id,nombre,correo,password_hash,face_encoding,foto_url",
        )

        if not usuario:
            return None

        stored_hash = usuario.get("password_hash")
        if not stored_hash:
            return None

        if stored_hash != self._hash_password(password):
            return None

        return usuario
