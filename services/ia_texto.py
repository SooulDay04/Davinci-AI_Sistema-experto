# backend/services/ia_texto.py
# ============================================================
# DavinciAI — Servicio de Inteligencia Artificial para Chat RAG
# Responsabilidad: embeddings, búsqueda vectorial en Supabase
# y extracción de respuestas desde los documentos indexados.
#
# No importa nada de FastAPI; es una capa de datos/lógica pura.
# ============================================================

import os
from datetime import datetime
from typing import Any, Dict, List, Tuple

import requests
from sentence_transformers import SentenceTransformer
from config import get_required_env

# ── Config Supabase ─────────────────────────────────────────
SUPABASE_URL = get_required_env("SUPABASE_URL")
SUPABASE_KEY = get_required_env("SUPABASE_KEY")

HEADERS_DB = {
    "apikey":        SUPABASE_KEY,
    "Authorization": f"Bearer {SUPABASE_KEY}",
    "Content-Type":  "application/json",
}

# ── Modelo de embeddings (singleton, se carga una sola vez) ─
print("⏳ Cargando modelo de embeddings...")
modelo = SentenceTransformer("all-mpnet-base-v2")
print("✅ Modelo listo.")

# ── Temas válidos para filtrar preguntas fuera de alcance ───
TEMAS_VALIDOS = [
    "inscripción", "inscripcion", "inscribir", "inscribirme", "inscri",
    "pago", "pagar", "referencia", "bancaria", "importe",
    "documento", "documentos", "acta", "curp", "certificado", "nss", "seguro",
    "inglés", "ingles", "gnosis", "grupo", "nivel", "horario",
    "psicométrico", "psicometrico", "examen", "computo",
    "paso", "pasos", "procedimiento", "tramite", "trámite",
    "folio", "contraseña", "sigae", "edificio",
    "control escolar", "nuevo ingreso", "aspirante", "médico", "medico",
]


# ============================================================
# FUNCIONES DE PROCESAMIENTO (privadas al módulo)
# ============================================================

def limpiar_texto(texto: str) -> str:
    """Normaliza espacios en blanco de una cadena."""
    return " ".join(texto.split())


def buscar_chunks(pregunta: str, limite: int = 6) -> List[Dict[str, Any]]:
    embedding = modelo.encode(pregunta).tolist()
    url  = f"{SUPABASE_URL}/rest/v1/rpc/buscar_chunks"
    data = {"query_embedding": embedding, "limite": limite}
    
    try:
        response = requests.post(url, headers=HEADERS_DB, json=data, timeout=10)
        # ← Agrega esto temporalmente para ver el error exacto
        print(f"[buscar_chunks] Status: {response.status_code}")
        print(f"[buscar_chunks] URL: {url}")
        print(f"[buscar_chunks] Response: {response.text[:500]}")
        
        if response.status_code == 200:
            return response.json()
        return []
    except Exception as e:
        print(f"[buscar_chunks] Excepción: {e}")
        return []


def detectar_categoria(pregunta: str) -> str:
    """
    Clasifica la pregunta en una categoría temática mediante
    coincidencia de palabras clave, para luego filtrar chunks relevantes.
    """
    p = pregunta.lower()

    if "inscri" in p or "registro" in p or "nuevo ingreso" in p or "aspirante" in p:
        return "inscripcion"
    if any(x in p for x in ["pago", "pagar", "referencia", "bancaria", "cuánto", "costo", "importe"]):
        return "pago"
    if any(x in p for x in ["documento", "acta", "curp", "certificado", "nss", "médico", "medico", "seguro"]):
        return "documentos"
    if any(x in p for x in ["inglés", "ingles", "gnosis", "grupo", "nivel", "horario"]):
        return "ingles"
    if any(x in p for x in ["psicométrico", "psicometrico", "examen", "computo", "edificio b"]):
        return "psicometrico"
    if any(x in p for x in ["paso", "pasos", "procedimiento", "tramite", "trámite", "hacer", "hago"]):
        return "procedimiento"
    if any(x in p for x in ["teléfono", "telefono", "correo", "contacto", "comunicar", "extensión"]):
        return "contacto"

    return "general"


def filtrar_chunks(chunks: List[Dict], categoria: str) -> List[Dict]:
    """
    Filtra la lista de chunks devuelta por Supabase conservando solo
    los que contienen términos relacionados con la categoría detectada.
    """
    FILTROS: Dict[str, List[str]] = {
        "inscripcion":  ["inscri", "paso", "ingreso", "aspirante"],
        "pago":         ["pago", "referencia", "bancaria", "importe"],
        "documentos":   ["acta", "curp", "certificado", "documento", "médico", "nss"],
        "ingles":       ["inglés", "ingles", "gnosis", "grupo", "nivel"],
        "psicometrico": ["psicométrico", "psicometrico", "computo", "edificio b"],
        "procedimiento":["paso", "procedimiento", "inscri"],
        "contacto":     ["teléfono", "telefono", "correo", "extensi"],
    }

    if categoria == "general":
        return chunks  # sin filtro adicional

    palabras = FILTROS.get(categoria, [])
    return [
        c for c in chunks
        if any(p in c.get("texto", "").lower() for p in palabras)
    ]


def extraer_oraciones(texto: str, pregunta: str, max_oraciones: int = 4) -> str:
    """
    Divide el texto del chunk en oraciones, les asigna un score
    según cuántas palabras clave de la pregunta contienen,
    y devuelve las mejores (máx. `max_oraciones`).
    """
    texto = limpiar_texto(texto)
    palabras_clave = {p for p in pregunta.lower().split() if len(p) > 3}

    # Separadores para fragmentar el texto
    separadores = [". ", ": ", " PASO ", " IMPORTANTE", " AVISO", " NOTA"]
    oraciones = [texto]
    for sep in separadores:
        nuevas: List[str] = []
        for fragmento in oraciones:
            nuevas.extend(fragmento.split(sep))
        oraciones = nuevas

    RUIDO = ["uruapan-carapan", "tecuruapan.edu", "e-mail:", "tels.", "col. la basilia"]

    puntuadas: List[Tuple[int, str]] = []
    for oracion in oraciones:
        oracion = oracion.strip()
        if len(oracion) < 20:
            continue
        if any(x in oracion.lower() for x in RUIDO):
            continue
        score = len(palabras_clave & set(oracion.lower().split()))
        puntuadas.append((score, oracion))

    puntuadas.sort(reverse=True)
    mejores = [o for score, o in puntuadas if score > 0][:max_oraciones]
    if mejores:
        return "\n".join(mejores)

    limpias = [o for _, o in puntuadas if not any(x in o.lower() for x in RUIDO)]
    return "\n".join(limpias[:3]) if limpias else "Consulta el documento para más detalles."


# ============================================================
# FUNCIÓN PRINCIPAL (punto de entrada para el router)
# ============================================================

def responder(pregunta: str) -> Tuple[str, List[str]]:
    """
    Núcleo RAG del asistente.
    Recibe la pregunta del usuario y devuelve (texto_respuesta, fuentes).

    El router de FastAPI llama a esta función; toda la inteligencia
    está aquí, desacoplada de HTTP.
    """
    p = pregunta.lower().strip()

    # ── Respuestas inmediatas (sin buscar en BD) ─────────────
    SALUDOS    = {"hola", "hello", "buenas", "buenos dias", "buenas tardes",
                  "buenas noches", "que tal", "hola que tal"}
    DESPEDIDAS = {"adios", "adiós", "bye", "hasta luego"}

    if p in SALUDOS:
        return (
            "Hola 👋 Soy el asistente virtual del ITSU. Puedo ayudarte con información "
            "sobre inscripciones, pagos, documentos y grupos de inglés.",
            [],
        )
    if p in DESPEDIDAS:
        return "Hasta luego 👋", []
    if "gracias" in p:
        return "De nada 😊 ¿Tienes alguna otra duda?", []
    if "quien eres" in p or "que eres" in p or "qué eres" in p:
        return (
            "Soy el asistente virtual del ITSU, especializado en información sobre "
            "inscripciones a nuevo ingreso y grupos de inglés.",
            [],
        )
    if "hora" in p or "fecha" in p:
        ahora = datetime.now()
        return f"Fecha: {ahora.strftime('%d/%m/%Y')}\nHora: {ahora.strftime('%I:%M:%S %p')}", []

    # ── Guardia de tema ──────────────────────────────────────
    if not any(tema in p for tema in TEMAS_VALIDOS):
        return (
            "Solo puedo responder preguntas sobre el proceso de inscripción del ITSU, "
            "pagos, documentos requeridos y grupos de inglés.",
            [],
        )

    # ── Búsqueda vectorial ───────────────────────────────────
    chunks = buscar_chunks(pregunta)
    if not chunks:
        return "No encontré información en los documentos.", []

    relevantes = [c for c in chunks if c.get("similitud", 0) >= 0.25] or chunks[:3]

    categoria = detectar_categoria(pregunta)
    filtrados = filtrar_chunks(relevantes, categoria)
    usar      = filtrados if filtrados else relevantes

    mejor    = usar[0]
    nombre   = mejor.get("nombre", "Documento")
    texto    = mejor.get("texto", "")
    extracto = extraer_oraciones(texto, pregunta)
    fuentes  = list({c.get("nombre", "") for c in usar if c.get("nombre")})

    return f"📄 {nombre}:\n\n{extracto}", fuentes

