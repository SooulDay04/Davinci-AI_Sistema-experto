# backend/services/ia_vision.py
# ============================================================
# DavinciAI — Servicio de Visión Artificial
# Responsabilidad única: procesar imágenes Base64 y extraer
# los encodings faciales de 128 dimensiones.
#
# Dependencias:
#   pip install face_recognition opencv-python numpy
#
# Nota sobre face_recognition:
#   - Usa dlib internamente; en Linux requiere: cmake, dlib.
#   - En macOS/Windows: pip install face_recognition suele funcionar directo.
#   - En producción (Docker) añadir al Dockerfile:
#       RUN apt-get install -y cmake libopenblas-dev
# ============================================================

import base64
import io
import logging
from typing import Optional

import cv2
import face_recognition
import numpy as np

logger = logging.getLogger(__name__)


class FaceVisionService:
    """
    Servicio que encapsula toda la lógica de visión artificial.
    Se instancia una vez en el ciclo de vida de FastAPI (singleton).
    """

    # Tolerancia para comparar rostros (menor = más estricto).
    # 0.5 es muy seguro; 0.6 es el valor por defecto de face_recognition.
    TOLERANCE: float = 0.50

    # ------------------------------------------------------------------ #
    # Helpers privados                                                     #
    # ------------------------------------------------------------------ #

    def _base64_to_ndarray(self, image_b64: str) -> np.ndarray:
        """
        Convierte un string Base64 (con o sin prefijo data:image/...) a
        un array NumPy en formato RGB (lo que espera face_recognition).

        Args:
            image_b64: String Base64 de la imagen capturada desde el canvas.

        Returns:
            np.ndarray con shape (H, W, 3) en RGB.

        Raises:
            ValueError: Si el Base64 es inválido o la imagen no se puede decodificar.
        """
        # Eliminar el prefijo "data:image/jpeg;base64," si viene del canvas
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]

        try:
            img_bytes = base64.b64decode(image_b64)
        except Exception as exc:
            raise ValueError(f"Base64 inválido: {exc}") from exc

        # Decodificar con OpenCV
        nparr = np.frombuffer(img_bytes, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img_bgr is None:
            raise ValueError("No se pudo decodificar la imagen. Verifica el formato.")

        # face_recognition trabaja en RGB, OpenCV en BGR → convertir
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        return img_rgb

    # ------------------------------------------------------------------ #
    # API pública                                                          #
    # ------------------------------------------------------------------ #

    def obtener_encoding(self, image_b64: str) -> list[float]:
        """
        Recibe una imagen en Base64, detecta el rostro más prominente
        y devuelve su encoding de 128 dimensiones como lista Python.

        Args:
            image_b64: String Base64 de la foto capturada.

        Returns:
            Lista de 128 floats (el "fingerprint" facial).

        Raises:
            ValueError: Si no se detecta exactamente un rostro.
        """
        img_rgb = self._base64_to_ndarray(image_b64)

        # model="hog" es más rápido (CPU); model="cnn" es más preciso (GPU).
        ubicaciones = face_recognition.face_locations(img_rgb, model="hog")

        if len(ubicaciones) == 0:
            raise ValueError(
                "No se detectó ningún rostro. Asegúrate de que tu cara "
                "sea visible y haya buena iluminación."
            )

        if len(ubicaciones) > 1:
            logger.warning(
                "Se detectaron %d rostros; se usará el primero.", len(ubicaciones)
            )

        # Calcular encoding solo para el primer (mayor) rostro detectado
        encodings = face_recognition.face_encodings(img_rgb, known_face_locations=[ubicaciones[0]])

        if not encodings:
            raise ValueError(
                "Se detectó un rostro pero no se pudo calcular el encoding. "
                "Intenta con mejor iluminación o más cercanía a la cámara."
            )

        # Convertir de np.ndarray a lista Python (serializable a JSON/JSONB)
        return encodings[0].tolist()

    def comparar_encodings(
        self,
        encoding_guardado: list[float],
        encoding_nuevo: list[float],
    ) -> tuple[bool, float]:
        """
        Compara el encoding almacenado en BD con el de la foto actual.

        Args:
            encoding_guardado: Lista de 128 floats de la BD (registro).
            encoding_nuevo: Lista de 128 floats de la foto de login.

        Returns:
            Tupla (coincide: bool, distancia: float).
            - coincide: True si la distancia está dentro de la tolerancia.
            - distancia: Qué tan "lejos" están los dos rostros (0 = idéntico).
        """
        enc_guardado_np = np.array(encoding_guardado)
        enc_nuevo_np    = np.array(encoding_nuevo)

        # compare_faces devuelve lista de bool (True = match)
        resultados = face_recognition.compare_faces(
            [enc_guardado_np], enc_nuevo_np, tolerance=self.TOLERANCE
        )
        distancia = float(
            face_recognition.face_distance([enc_guardado_np], enc_nuevo_np)[0]
        )

        coincide = bool(resultados[0])
        logger.info(
            "Comparación facial → coincide=%s | distancia=%.4f | tolerancia=%.2f",
            coincide, distancia, self.TOLERANCE,
        )
        return coincide, distancia

    def base64_a_bytes(self, image_b64: str) -> bytes:
        """
        Convierte Base64 a bytes crudos para subir al Storage de Supabase.

        Args:
            image_b64: String Base64 (con o sin prefijo data:...).

        Returns:
            bytes de la imagen en su formato original (JPEG/PNG).
        """
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]
        return base64.b64decode(image_b64)