"""Pruebas unitarias para alineación canónica 5p, Flip TTA, modelos ONNX y Modo Versus."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

from herramientas.modo_versus import PROYECTO_DIR, evaluar_carpeta_fotos
from nucleo.alineacion import (
    PLANTILLA_5P_112,
    alinear_rostro_5p,
    extraer_5_puntos_landmarker,
    extraer_puntos_blazeface,
)
from nucleo.base_datos import RepositorioLIS
from nucleo.reconocimiento import (
    ExtractorArcFaceONNX,
    ExtractorFaceNetRapido,
    ExtractorSFaceOpenCV,
    obtener_extractor,
)


def test_alineacion_5p_y_3p_corrige_rotacion():
    """Una rotación de +18° debe quedar enderezada sobre los puntos canónicos."""
    lienzo = np.zeros((240, 240, 3), dtype=np.uint8)
    pts_base = PLANTILLA_5P_112.copy() * 1.4 + np.array([42.0, 42.0], dtype=np.float32)

    centro = (120.0, 120.0)
    m_rot = cv.getRotationMatrix2D(centro, 18.0, 1.0)
    pts_rot = cv.transform(pts_base.reshape(1, -1, 2), m_rot).reshape(5, 2).astype(np.float32)

    # Pintar discos blancos exactamente sobre ambos ojos rotados
    for p in pts_rot[:2]:
        cv.circle(lienzo, (int(round(p[0])), int(round(p[1]))), 5, (255, 255, 255), -1)

    al_112 = alinear_rostro_5p(lienzo, pts_rot, tamano_salida=112)
    assert al_112 is not None and al_112.shape == (112, 112, 3)

    # En la imagen alineada, los discos blancos deben coincidir con los centros oculares de la plantilla
    for px, py in PLANTILLA_5P_112[:2]:
        assert al_112[int(round(py)), int(round(px))].mean() > 200

    # Fallback con 3 puntos (BlazeFace) a 160x160
    al_160 = alinear_rostro_5p(lienzo, pts_rot[:3], tamano_salida=160)
    assert al_160 is not None and al_160.shape == (160, 160, 3)

    assert alinear_rostro_5p(lienzo, None, 112) is None
    assert alinear_rostro_5p(None, pts_rot, 112) is None


def test_extraer_puntos_ordena_izquierda_a_derecha():
    lms = [SimpleNamespace(x=0.5, y=0.5) for _ in range(468)]
    for idx in (33, 133, 159, 145):
        lms[idx] = SimpleNamespace(x=0.70, y=0.40)  # ojo derecho en pantalla primero
    for idx in (362, 263, 386, 374):
        lms[idx] = SimpleNamespace(x=0.30, y=0.40)  # ojo izquierdo en pantalla después
    lms[1] = SimpleNamespace(x=0.50, y=0.55)
    lms[61] = SimpleNamespace(x=0.62, y=0.75)
    lms[291] = SimpleNamespace(x=0.38, y=0.75)

    pts5 = extraer_5_puntos_landmarker(lms, 200, 100)
    assert pts5 is not None and pts5.shape == (5, 2)
    assert pts5[0, 0] < pts5[1, 0]  # ojo izq < ojo der
    assert pts5[3, 0] < pts5[4, 0]  # comisura izq < comisura der

    det = SimpleNamespace(
        keypoints=[
            SimpleNamespace(x=0.7, y=0.4),
            SimpleNamespace(x=0.3, y=0.4),
            SimpleNamespace(x=0.5, y=0.55),
        ]
    )
    pts3 = extraer_puntos_blazeface(det, 200, 100)
    assert pts3 is not None and pts3.shape == (3, 2)
    assert pts3[0, 0] < pts3[1, 0]


def test_extractores_onnx_y_facenet_con_flip_tta():
    rng = np.random.default_rng(7)
    mitad = rng.integers(30, 220, size=(160, 80, 3), dtype=np.uint8)
    img_simetrica = np.hstack([mitad, mitad[:, ::-1, :]])

    facenet = ExtractorFaceNetRapido(resolucion=160)
    v_fn = facenet.generar_embedding(img_simetrica, usar_flip_tta=False)
    v_fn_tta = facenet.generar_embedding(img_simetrica, usar_flip_tta=True)
    assert v_fn is not None and v_fn.shape == (512,)
    assert v_fn_tta is not None and v_fn_tta.shape == (512,)
    assert math.isclose(float(np.linalg.norm(v_fn_tta)), 1.0, abs_tol=1e-4)
    assert np.allclose(v_fn, v_fn_tta, atol=1e-3)

    carpeta_onnx = PROYECTO_DIR / "modelos_onnx"
    modelos_esperados = [
        ("w600k_mbf.onnx", "arcface_w600k_mbf", 512),
        ("edgeface_s_gamma_05.onnx", "edgeface_s_gamma_05", 512),
    ]
    for archivo, etiqueta, dim in modelos_esperados:
        ruta = carpeta_onnx / archivo
        assert ruta.exists(), f"Falta modelo descargado: {ruta}"
        ext = ExtractorArcFaceONNX(ruta, fallback_facenet=False, etiqueta_modelo=etiqueta)
        assert ext.activo and ext.nombre_modelo == etiqueta
        v0 = ext.generar_embedding(img_simetrica, usar_flip_tta=False)
        v1 = ext.generar_embedding(img_simetrica, usar_flip_tta=True)
        assert v0 is not None and v0.shape == (dim,)
        assert v1 is not None and v1.shape == (dim,)
        assert math.isclose(float(np.linalg.norm(v1)), 1.0, abs_tol=1e-4)
        assert np.allclose(v0, v1, atol=1e-3)

    ruta_sface = carpeta_onnx / "face_recognition_sface_2021dec.onnx"
    assert ruta_sface.exists(), f"Falta modelo SFace: {ruta_sface}"
    sface = ExtractorSFaceOpenCV(ruta_sface)
    assert sface.dimension == 128 and sface.nombre_modelo == "sface_opencv"
    vs0 = sface.generar_embedding(img_simetrica, usar_flip_tta=False)
    vs1 = sface.generar_embedding(img_simetrica, usar_flip_tta=True)
    assert vs0 is not None and vs0.shape == (128,)
    assert vs1 is not None and vs1.shape == (128,)
    assert math.isclose(float(np.linalg.norm(vs1)), 1.0, abs_tol=1e-4)
    assert np.allclose(vs0, vs1, atol=1e-3)


def test_evaluar_carpeta_vacia_no_falla(tmp_path: Path):
    resumen = evaluar_carpeta_fotos(tmp_path / "inexistente", competidores=[])
    assert resumen["total_fotos"] == 0
    assert resumen["personas"] == []
    assert resumen["resultados"] == []


def test_obtener_extractor_edgeface_s_con_tta_y_multires():
    ext = obtener_extractor("edgeface_s")
    assert ext.nombre_modelo == "edgeface_s_gamma_05"
    assert ext.dimension == 512

    rng = np.random.default_rng(21)
    img = rng.integers(20, 230, size=(112, 112, 3), dtype=np.uint8)
    vec = ext.generar_embedding(img, resolucion=112, usar_flip_tta=True)
    assert vec is not None and vec.shape == (512,)
    assert math.isclose(float(np.linalg.norm(vec)), 1.0, abs_tol=1e-4)

    multi = ext.generar_embeddings_multiresolucion(img, usar_flip_tta=True)
    assert list(multi.keys()) == [112]
    assert multi[112].shape == (512,)


def test_repositorio_aisla_perfiles_edgeface_de_facenet(tmp_path: Path):
    repo = RepositorioLIS(ruta_db=tmp_path / "aislamiento_edgeface.db")
    repo.crear_o_actualizar_persona("Jonas")

    rng = np.random.default_rng(42)
    vecs_fn = []
    for _ in range(5):
        v = rng.normal(size=512).astype(np.float32)
        vecs_fn.append(v / np.linalg.norm(v))
    repo.guardar_embeddings_persona("Jonas", vecs_fn, modelo="vggface2", reemplazar=True, sincronizar_csv=False)

    assert repo.cargar_diccionario_embeddings(modelo="edgeface_s_gamma_05", con_fallback=False) == {}
    perfiles_ef = repo.listar_personas(modelo="edgeface_s_gamma_05")
    assert perfiles_ef[0]["cantidad_embeddings"] == 0

    vecs_ef = []
    for _ in range(5):
        v = rng.normal(size=512).astype(np.float32)
        vecs_ef.append(v / np.linalg.norm(v))
    repo.guardar_embeddings_persona(
        "Jonas", vecs_ef, modelo="edgeface_s_gamma_05", reemplazar=True, sincronizar_csv=False
    )

    perfiles_ef_despues = repo.listar_personas(modelo="edgeface_s_gamma_05")
    perfiles_fn_despues = repo.listar_personas(modelo="vggface2")
    assert perfiles_ef_despues[0]["cantidad_embeddings"] == 5
    assert perfiles_fn_despues[0]["cantidad_embeddings"] == 5


def test_edgeface_no_importa_torch_al_cargar():
    codigo = (
        "import sys; "
        "from nucleo.reconocimiento import obtener_extractor; "
        "ext = obtener_extractor('edgeface_s'); "
        "assert ext.nombre_modelo == 'edgeface_s_gamma_05'; "
        "assert 'torch' not in sys.modules, 'torch cargado innecesariamente'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", codigo],
        cwd=str(PROYECTO_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"

