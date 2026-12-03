"""Alineación geométrica canónica de rostros (5 puntos / fallback 3 puntos).

Lleva cualquier rostro detectado a la plantilla estándar de 112x112 (o reescalada
a 160x160 para FaceNet) mediante transformación de similitud usando los centros
oculares, punta de nariz y comisuras de la boca.
"""

from __future__ import annotations

from typing import Any, Sequence

import cv2 as cv
import numpy as np

# Plantilla canónica estándar de 5 puntos sobre 112x112 px (InsightFace / ArcFace)
PLANTILLA_5P_112: np.ndarray = np.array(
    [
        [38.2946, 51.6963],  # Ojo izquierdo (en la imagen)
        [73.5318, 51.5014],  # Ojo derecho (en la imagen)
        [56.0252, 71.7366],  # Punta de nariz
        [41.5493, 92.3655],  # Comisura izquierda
        [70.7299, 92.2041],  # Comisura derecha
    ],
    dtype=np.float32,
)

# Contornos oculares en MediaPipe FaceLandmarker (468 puntos)
_INDICES_OJO_A = (33, 133, 159, 145)
_INDICES_OJO_B = (362, 263, 386, 374)
_INDICE_NARIZ = 1
_INDICE_BOCA_A = 61
_INDICE_BOCA_B = 291


def _centro_grupo(landmarks: Sequence[Any], indices: tuple[int, ...], ancho: int, alto: int) -> np.ndarray:
    xs = [float(landmarks[i].x) * ancho for i in indices]
    ys = [float(landmarks[i].y) * alto for i in indices]
    return np.array([float(np.mean(xs)), float(np.mean(ys))], dtype=np.float32)


def extraer_5_puntos_landmarker(
    landmarks: Sequence[Any] | None,
    ancho: int,
    alto: int,
) -> np.ndarray | None:
    """Extrae los 5 puntos faciales canónicos en píxeles desde FaceLandmarker (468 puntos).

    Ordena siempre izquierda -> derecha en coordenadas de imagen para ser
    invariante a modo espejo.
    """
    req_max = max(*_INDICES_OJO_A, *_INDICES_OJO_B, _INDICE_NARIZ, _INDICE_BOCA_A, _INDICE_BOCA_B)
    if not landmarks or len(landmarks) <= req_max:
        return None

    ojo_a = _centro_grupo(landmarks, _INDICES_OJO_A, ancho, alto)
    ojo_b = _centro_grupo(landmarks, _INDICES_OJO_B, ancho, alto)
    ojo_izq, ojo_der = (ojo_a, ojo_b) if ojo_a[0] <= ojo_b[0] else (ojo_b, ojo_a)

    nariz = np.array(
        [float(landmarks[_INDICE_NARIZ].x) * ancho, float(landmarks[_INDICE_NARIZ].y) * alto],
        dtype=np.float32,
    )

    boca_a = np.array(
        [float(landmarks[_INDICE_BOCA_A].x) * ancho, float(landmarks[_INDICE_BOCA_A].y) * alto],
        dtype=np.float32,
    )
    boca_b = np.array(
        [float(landmarks[_INDICE_BOCA_B].x) * ancho, float(landmarks[_INDICE_BOCA_B].y) * alto],
        dtype=np.float32,
    )
    boca_izq, boca_der = (boca_a, boca_b) if boca_a[0] <= boca_b[0] else (boca_b, boca_a)

    return np.vstack([ojo_izq, ojo_der, nariz, boca_izq, boca_der]).astype(np.float32)


def extraer_puntos_blazeface(
    deteccion: Any,
    ancho: int,
    alto: int,
) -> np.ndarray | None:
    """Extrae 3 keypoints (ojos + nariz) en píxeles desde una detección de BlazeFace."""
    kps = getattr(deteccion, "keypoints", None)
    if not kps or len(kps) < 3:
        return None

    kp_a = np.array([float(kps[0].x) * ancho, float(kps[0].y) * alto], dtype=np.float32)
    kp_b = np.array([float(kps[1].x) * ancho, float(kps[1].y) * alto], dtype=np.float32)
    ojo_izq, ojo_der = (kp_a, kp_b) if kp_a[0] <= kp_b[0] else (kp_b, kp_a)
    nariz = np.array([float(kps[2].x) * ancho, float(kps[2].y) * alto], dtype=np.float32)
    return np.vstack([ojo_izq, ojo_der, nariz]).astype(np.float32)


def alinear_rostro_5p(
    imagen_bgr: np.ndarray | None,
    puntos: np.ndarray | None,
    tamano_salida: int = 112,
) -> np.ndarray | None:
    """Alinea el rostro mediante transformación de similitud a ``tamano_salida x tamano_salida``."""
    if imagen_bgr is None or imagen_bgr.size == 0 or puntos is None:
        return None

    pts_src = np.asarray(puntos, dtype=np.float32)
    if pts_src.ndim != 2 or pts_src.shape[1] != 2 or pts_src.shape[0] not in (3, 5):
        return None

    escala = float(tamano_salida) / 112.0
    pts_dst = (PLANTILLA_5P_112[: pts_src.shape[0]] * escala).astype(np.float32)

    metodo = cv.RANSAC if pts_src.shape[0] == 5 else cv.LMEDS
    matriz, _ = cv.estimateAffinePartial2D(pts_src, pts_dst, method=metodo, ransacReprojThreshold=100.0)
    if matriz is None:
        matriz, _ = cv.estimateAffinePartial2D(pts_src, pts_dst, method=cv.LMEDS)
    if matriz is None:
        return None

    return cv.warpAffine(
        imagen_bgr,
        matriz,
        (int(tamano_salida), int(tamano_salida)),
        flags=cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT_101,
    )

