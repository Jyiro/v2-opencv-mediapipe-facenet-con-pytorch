"""Pruebas unitarias puras para desempaquetado Y10B, IR y anti-spoofing 3D."""

from __future__ import annotations

import json
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib import error as urlerror
from urllib import request as urlrequest

import numpy as np
import pytest

from hardware.camara import LectorVideoSeguro, normalizar_origen_camara
from nucleo.base_datos import RepositorioLIS
from nucleo.kinect import (
    AdaptadorKinectOpenCV,
    CapturaKinectLibfreenect,
    ResultadoAntiSpoof3D,
    aplicar_capa_kinect,
    colorear_profundidad_mm,
    desempaquetar_y10b,
    evaluar_antispoof_3d,
    normalizar_ir_a_u8,
)
from nucleo.pose import (
    GuiaBarridoLibre3D,
    PoseCabeza,
    evaluar_verificacion_3d_enrolamiento,
)
import portero.servidor_portero as sp


def _empaquetar_y10b(valores_u16: np.ndarray) -> np.ndarray:
    """Empaqueta una matriz (alto, ancho) de 10-bit en formato Y10B big-endian."""
    planos = np.asarray(valores_u16, dtype=np.uint16).reshape(-1, 4)
    p0, p1, p2, p3 = planos[:, 0], planos[:, 1], planos[:, 2], planos[:, 3]
    b0 = (p0 >> 2) & 0xFF
    b1 = ((p0 & 0x03) << 6) | ((p1 >> 4) & 0x3F)
    b2 = ((p1 & 0x0F) << 4) | ((p2 >> 6) & 0x0F)
    b3 = ((p2 & 0x3F) << 2) | ((p3 >> 8) & 0x03)
    b4 = p3 & 0xFF
    return np.stack([b0, b1, b2, b3, b4], axis=1).astype(np.uint8).reshape(-1)


def test_desempaquetar_y10b_roundtrip() -> None:
    patron = np.tile(np.array([0, 1023, 512, 341], dtype=np.uint16), (4, 1))
    empaquetado = _empaquetar_y10b(patron)
    recuperado = desempaquetar_y10b(empaquetado, ancho=4, alto=4)

    assert recuperado.shape == (4, 4)
    assert recuperado.dtype == np.uint16
    np.testing.assert_array_equal(recuperado, patron)

    with pytest.raises(ValueError):
        desempaquetar_y10b(empaquetado[:-1], ancho=4, alto=4)


def test_normalizar_ir_a_u8_uniforme_y_gradiente() -> None:
    uniforme = np.full((32, 32), 250, dtype=np.uint16)
    out_uni = normalizar_ir_a_u8(uniforme, usar_clahe=True)
    assert out_uni.shape == (32, 32)
    assert out_uni.dtype == np.uint8
    assert int(out_uni.max()) == 0

    gradiente = np.tile(np.linspace(100, 900, 64, dtype=np.uint16), (64, 1))
    out_lineal = normalizar_ir_a_u8(gradiente, usar_clahe=False)
    out_clahe = normalizar_ir_a_u8(gradiente, usar_clahe=True)

    assert out_lineal.dtype == np.uint8 and out_clahe.dtype == np.uint8
    assert int(out_lineal[:, -1].mean()) > int(out_lineal[:, 0].mean())
    assert int(out_clahe[:, -1].mean()) > int(out_clahe[:, 0].mean())


def test_colorear_profundidad_mm() -> None:
    depth = np.array(
        [
            [0, 1000],
            [5000, 1500],
        ],
        dtype=np.uint16,
    )
    img = colorear_profundidad_mm(depth, min_mm=500, max_mm=2500)
    assert img.shape == (2, 2, 3)
    assert img.dtype == np.uint8
    assert tuple(img[0, 0]) == (20, 20, 20)
    assert tuple(img[1, 0]) == (20, 20, 20)
    assert tuple(img[0, 1]) != (20, 20, 20)


def test_antispoof_3d_plano_frontal_es_spoof() -> None:
    depth = np.full((240, 320), 900, dtype=np.uint16)
    res = evaluar_antispoof_3d(depth, (80, 40, 160, 160))
    assert res.es_real is False
    assert res.etiqueta == "SPOOF PLANO"
    assert res.desvio_plano_mm == pytest.approx(0.0, abs=1e-3)


def test_antispoof_3d_plano_inclinado_es_spoof() -> None:
    xs = np.linspace(780, 1020, 320, dtype=np.float32)
    depth = np.tile(xs, (240, 1)).round().astype(np.uint16)
    res = evaluar_antispoof_3d(depth, (60, 30, 200, 180))
    assert res.es_real is False
    assert res.etiqueta == "SPOOF PLANO"
    assert res.desvio_plano_mm < 1.0


def test_antispoof_3d_rostro_3d_es_real() -> None:
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = 160.0, 120.0
    # Fondo facial ~925 mm + puente nasal saliente (~40 mm más cerca en el centro)
    nariz = 40.0 * np.exp(-(((xx - cx) / 22.0) ** 2 + ((yy - cy) / 36.0) ** 2))
    depth = np.round(925.0 - nariz).astype(np.uint16)

    res = evaluar_antispoof_3d(depth, (60, 20, 200, 200))
    assert res.es_real is True
    assert res.etiqueta == "REAL 3D"
    assert res.relieve_nariz_mm > 15.0
    assert res.desvio_plano_mm > 8.0


def test_antispoof_3d_sin_profundidad() -> None:
    depth = np.zeros((240, 320), dtype=np.uint16)
    res = evaluar_antispoof_3d(depth, (80, 40, 160, 160))
    assert res.es_real is None
    assert res.etiqueta == "SIN PROFUNDIDAD"


def test_libfreenect_cambiar_modo_detiene_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    llamadas = {"stop": 0}
    sleeps: list[float] = []

    def _stop() -> None:
        llamadas["stop"] += 1

    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append(float(s)))

    cam = object.__new__(CapturaKinectLibfreenect)
    cam.indice = 0
    cam.modo = "ir"
    cam._lib = SimpleNamespace(freenect_sync_stop=_stop)

    cam.cambiar_modo("rgb")
    assert cam.modo == "rgb"
    assert llamadas["stop"] == 1
    assert sleeps == [0.15]

    cam.cambiar_modo("rgb")
    assert llamadas["stop"] == 1
    assert sleeps == [0.15]

    with pytest.raises(ValueError):
        cam.cambiar_modo("otro")


def test_normalizar_origen_camara_kinect() -> None:
    assert normalizar_origen_camara("kinect") == "kinect_rgb"
    assert normalizar_origen_camara("kinect_rgb") == "kinect_rgb"
    assert normalizar_origen_camara("kinect-rgb") == "kinect_rgb"
    assert normalizar_origen_camara("kinect_ir") == "kinect_ir"
    assert normalizar_origen_camara("KINECT-IR") == "kinect_ir"
    assert normalizar_origen_camara("simulada") == "simulada"


def test_aplicar_capa_kinect_modos() -> None:
    frame = np.full((120, 160, 3), 80, dtype=np.uint8)
    depth = np.zeros((60, 80), dtype=np.uint16)
    depth[10:50, 20:60] = 950

    sin_capa = aplicar_capa_kinect(frame, depth, "ninguna")
    assert sin_capa is frame

    con_puntos = aplicar_capa_kinect(
        frame, depth, "puntos", cajas=[(40, 20, 80, 80)]
    )
    assert con_puntos.shape == frame.shape
    assert np.any(con_puntos != frame)
    # Fuera de la región válida debe conservar el fondo sin pintar puntos
    assert tuple(con_puntos[2, 2]) == (80, 80, 80)

    con_prof = aplicar_capa_kinect(frame, depth, "profundidad")
    assert con_prof.shape == frame.shape
    assert np.any(con_prof[30:90, 50:110] != 80)
    assert tuple(con_prof[0, 0]) == (80, 80, 80)


def test_servidor_camara_configurar_kinect_y_capa(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_tmp = RepositorioLIS(ruta_db=tmp_path / "test_kinect_web.db")
    monkeypatch.setattr(sp, "repositorio", repo_tmp)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), sp.ManejadorPortero)
    hilo = threading.Thread(target=srv.serve_forever, daemon=True)
    hilo.start()
    puerto = srv.server_address[1]

    def _post(body: dict) -> tuple[int, dict]:
        req = urlrequest.Request(
            f"http://127.0.0.1:{puerto}/camara/configurar",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlrequest.urlopen(req, timeout=3) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urlerror.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    try:
        st1, d1 = _post({"fuente": "kinect_rgb"})
        assert st1 == 200 and d1["fuente"] == "kinect_rgb" and d1["capa_kinect"] == "puntos"

        st2, d2 = _post({"capa_kinect": "profundidad"})
        assert st2 == 200 and d2["fuente"] == "kinect_rgb" and d2["capa_kinect"] == "profundidad"

        st3, d3 = _post({"capa_kinect": "invalida"})
        assert st3 == 400 and d3["ok"] is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_lector_video_seguro_no_bloquea_con_camara_colgada() -> None:
    desbloquear = threading.Event()
    liberada = False

    class CamaraColgada:
        def isOpened(self) -> bool:
            return True

        def read(self):
            desbloquear.wait(timeout=3.0)
            return False, None

        def release(self) -> None:
            nonlocal liberada
            liberada = True

    lector = LectorVideoSeguro(CamaraColgada())
    try:
        t0 = time.perf_counter()
        ok, frame = lector.read()
        dt_read = time.perf_counter() - t0
        assert ok is False and frame is None
        assert dt_read < 0.1

        t1 = time.perf_counter()
        lector.release()
        dt_rel = time.perf_counter() - t1
        assert dt_rel < 0.45
        assert liberada is False
    finally:
        desbloquear.set()

    class CamaraOk:
        def __init__(self) -> None:
            self.cerrada = False

        def isOpened(self) -> bool:
            return not self.cerrada

        def read(self):
            time.sleep(0.005)
            return True, np.zeros((16, 16, 3), dtype=np.uint8)

        def release(self) -> None:
            self.cerrada = True

    cam_ok = CamaraOk()
    lector_ok = LectorVideoSeguro(cam_ok)
    try:
        leido = (False, None)
        for _ in range(30):
            leido = lector_ok.read()
            if leido[0]:
                break
            time.sleep(0.01)
        assert leido[0] is True and leido[1] is not None and leido[1].shape == (16, 16, 3)
    finally:
        lector_ok.release()
    assert cam_ok.cerrada is True


def test_verificacion_3d_enrolamiento_distancia_puntos_y_volumen() -> None:
    sin_kinect = evaluar_verificacion_3d_enrolamiento(None, sector="frente")
    assert sin_kinect.tiene_profundidad is False and sin_kinect.ok is True

    cerca = evaluar_verificacion_3d_enrolamiento(
        ResultadoAntiSpoof3D(True, "REAL 3D", 420.0, 14.0, 16.0, 0.85), sector="frente"
    )
    assert cerca.ok is False and cerca.distancia_ok is False and "Muy cerca" in cerca.mensaje

    lejos = evaluar_verificacion_3d_enrolamiento(
        ResultadoAntiSpoof3D(True, "REAL 3D", 1450.0, 14.0, 16.0, 0.85), sector="frente"
    )
    assert lejos.ok is False and lejos.distancia_ok is False and "Muy lejos" in lejos.mensaje

    pocos_pts = evaluar_verificacion_3d_enrolamiento(
        ResultadoAntiSpoof3D(None, "SIN PROFUNDIDAD", 780.0, 12.0, 12.0, 0.15), sector="frente"
    )
    assert pocos_pts.ok is False and pocos_pts.puntos_ok is False and pocos_pts.cobertura_pct == 15

    spoof_centro = evaluar_verificacion_3d_enrolamiento(
        ResultadoAntiSpoof3D(False, "SPOOF PLANO", 800.0, 1.5, 1.0, 0.90), sector="frente"
    )
    assert spoof_centro.ok is False and spoof_centro.es_3d_real is False

    giro_lateral_curvo = evaluar_verificacion_3d_enrolamiento(
        ResultadoAntiSpoof3D(False, "SPOOF PLANO", 790.0, 11.0, 2.0, 0.82), sector="derecha"
    )
    assert giro_lateral_curvo.ok is True and giro_lateral_curvo.es_3d_real is True

    centro_optimo = evaluar_verificacion_3d_enrolamiento(
        ResultadoAntiSpoof3D(True, "REAL 3D", 780.0, 15.0, 18.0, 0.88), sector="frente"
    )
    assert centro_optimo.ok is True and centro_optimo.distancia_cm == 78.0 and centro_optimo.cobertura_pct == 88


def test_guia_barrido_libre_3d_sin_orden_y_mejor_nitidez() -> None:
    guia = GuiaBarridoLibre3D(cantidad=5, frames_por_sector=2)
    r3d_centro = ResultadoAntiSpoof3D(True, "REAL 3D", 780.0, 14.0, 16.0, 0.85)
    r3d_giro = ResultadoAntiSpoof3D(False, "SPOOF PLANO", 780.0, 11.0, 3.0, 0.78)
    r3d_cerca = ResultadoAntiSpoof3D(True, "REAL 3D", 400.0, 14.0, 16.0, 0.85)

    # Empezar en izquierda (orden libre), luego un frame demasiado cerca no debe resetear
    r1 = guia.actualizar(PoseCabeza(-25.0, 0.0), nitidez=40.0, res_3d=r3d_giro)
    assert r1.capturar is True and r1.sector_captura == "izquierda"
    assert guia.conteos["izquierda"] == 1

    r_err = guia.actualizar(PoseCabeza(-25.0, 0.0), nitidez=99.0, res_3d=r3d_cerca)
    assert r_err.capturar is False and r_err.coincide is False
    assert guia.conteos["izquierda"] == 1  # no resetea el progreso previo

    # Segundo frame en izquierda con mayor nitidez -> actualiza mejor muestra y cierra sector
    r2 = guia.actualizar(PoseCabeza(-26.0, 1.0), nitidez=85.0, res_3d=r3d_giro)
    assert r2.capturar is True and r2.sector_recien_completado is True
    assert "izquierda" in r2.hechas

    # Tercer frame menos nítido en izquierda ya completada no sobreescribe la mejor muestra
    r3 = guia.actualizar(PoseCabeza(-25.0, 0.0), nitidez=50.0, res_3d=r3d_giro)
    assert r3.capturar is False

    # Completar el resto en orden cualquiera: abajo -> frente -> arriba -> derecha
    for pose, r3d in (
        (PoseCabeza(0.0, -14.0), r3d_giro),
        (PoseCabeza(0.0, -15.0), r3d_giro),
        (PoseCabeza(0.0, 0.0), r3d_centro),
        (PoseCabeza(2.0, 1.0), r3d_centro),
        (PoseCabeza(0.0, 14.0), r3d_giro),
        (PoseCabeza(1.0, 15.0), r3d_giro),
        (PoseCabeza(26.0, 0.0), r3d_giro),
    ):
        res_mid = guia.actualizar(pose, nitidez=70.0, res_3d=r3d)
        assert res_mid.completado is False

    fin = guia.actualizar(PoseCabeza(28.0, 0.0), nitidez=75.0, res_3d=r3d_giro)
    assert fin.completado is True
    assert fin.progreso_total == 1.0
    assert set(fin.hechas) == {"frente", "derecha", "izquierda", "arriba", "abajo"}


def test_adaptador_kinect_pausar_y_reanudar() -> None:
    eventos = {"pausas": 0, "cierres": 0, "lecturas": 0}

    class CamMock:
        backend = "libfreenect"
        soporta_profundidad = True
        modo = "rgb"

        def pausar(self) -> None:
            eventos["pausas"] += 1

        def cerrar(self) -> None:
            eventos["cierres"] += 1

        def cambiar_modo(self, nuevo_modo: str) -> None:
            self.modo = nuevo_modo

        def leer(self, usar_clahe: bool = True):
            eventos["lecturas"] += 1
            return np.zeros((8, 8, 3), dtype=np.uint8), np.full((8, 8), 800, dtype=np.uint16)

    adapt = object.__new__(AdaptadorKinectOpenCV)
    adapt._cam = CamMock()
    adapt.usar_clahe = True
    adapt.ultimo_depth_mm = None
    adapt._abierto = True
    adapt._pausado = False

    adapt.pausar()
    adapt.pausar()  # idempotente
    assert adapt.pausado is True and adapt.isOpened() is True
    assert eventos["pausas"] == 1

    ok, frame = adapt.read()
    assert ok is True and frame is not None
    assert adapt.pausado is False
    assert eventos["lecturas"] == 1

    adapt.release()
    assert adapt.isOpened() is False
    assert eventos["cierres"] == 1

