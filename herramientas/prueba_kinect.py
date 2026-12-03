"""Herramienta de prueba rápida en vivo para Microsoft Kinect v1 (IR / RGB / 3D).

Uso habitual (funciona de inmediato en IR/RGB vía V4L2 ``gspca_kinect`` y
detecta automáticamente ``libfreenect_sync.so`` si está instalada para 3D):
    python -m herramientas.prueba_kinect --modo ir
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import time
from typing import Any

import cv2 as cv
import mediapipe as mp
import numpy as np

from nucleo.kinect import (
    abrir_kinect,
    colorear_profundidad_mm,
    evaluar_antispoof_3d,
)

PROYECTO_DIR = Path(__file__).resolve().parent.parent
RUTA_DETECTOR_CARAS = PROYECTO_DIR / "mediapipe" / "blaze_face_short_range.tflite"
CARPETA_CAPTURAS = PROYECTO_DIR / "datos" / "pruebas_locales"
VENTANA = "LIS - Prueba Kinect v1 (IR / RGB / 3D)"


def _crear_detector_blazeface(
    ruta_modelo: Path = RUTA_DETECTOR_CARAS,
    min_confianza: float = 0.5,
) -> Any | None:
    """Inicializa MediaPipe FaceDetector si el modelo está disponible."""
    if not ruta_modelo.exists():
        return None
    base_options = mp.tasks.BaseOptions(model_asset_path=str(ruta_modelo))
    opciones = mp.tasks.vision.FaceDetectorOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=min_confianza,
    )
    return mp.tasks.vision.FaceDetector.create_from_options(opciones)


def _detectar_rostros(
    detector: Any | None,
    frame_bgr: np.ndarray,
) -> list[tuple[tuple[int, int, int, int], float]]:
    """Detecta rostros sobre un frame BGR y devuelve ``[(caja_xywh, score)]``."""
    if detector is None or frame_bgr is None or frame_bgr.size == 0:
        return []

    fh, fw = frame_bgr.shape[:2]
    rgb = np.ascontiguousarray(cv.cvtColor(frame_bgr, cv.COLOR_BGR2RGB))
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = detector.detect(mp_img)
    detecciones = getattr(res, "detections", None) or []

    salida: list[tuple[tuple[int, int, int, int], float]] = []
    for det in detecciones:
        bb = det.bounding_box
        x = max(0, int(bb.origin_x))
        y = max(0, int(bb.origin_y))
        w = min(fw - x, int(bb.width))
        h = min(fh - y, int(bb.height))
        if w <= 0 or h <= 0:
            continue
        cats = getattr(det, "categories", None) or []
        score = float(cats[0].score) if cats else 0.0
        salida.append(((x, y, w, h), score))
    return salida


def _color_antispoof(es_real: bool | None) -> tuple[int, int, int]:
    if es_real is True:
        return (60, 220, 90)
    if es_real is False:
        return (60, 70, 240)
    return (0, 210, 240)


def _dibujar_hud(
    frame_bgr: np.ndarray,
    depth_mm: np.ndarray | None,
    detecciones: list[tuple[tuple[int, int, int, int], float]],
    *,
    backend: str,
    modo: str,
    usar_clahe: bool,
    fps: float,
) -> np.ndarray:
    """Dibuja cajas faciales, métricas 3D (si hay depth) y barra de ayuda."""
    lienzo = frame_bgr.copy()
    prof_bgr = colorear_profundidad_mm(depth_mm) if depth_mm is not None else None

    for caja, score in detecciones:
        x, y, w, h = caja
        if depth_mm is not None:
            res_3d = evaluar_antispoof_3d(depth_mm, caja)
            color = _color_antispoof(res_3d.es_real)
            texto_sup = f"{res_3d.etiqueta} ({score:.2f})"
            texto_inf = (
                f"dist={res_3d.distancia_media_mm:.0f}mm "
                f"plano_std={res_3d.desvio_plano_mm:.1f}mm "
                f"nariz={res_3d.relieve_nariz_mm:+.1f}mm"
            )
        else:
            color = (0, 220, 140)
            texto_sup = f"Rostro {modo.upper()} ({score:.2f})"
            texto_inf = None

        cv.rectangle(lienzo, (x, y), (x + w, y + h), color, 2)
        cv.putText(
            lienzo,
            texto_sup,
            (x, max(20, y - 8)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv.LINE_AA,
        )
        if texto_inf:
            cv.putText(
                lienzo,
                texto_inf,
                (x, min(lienzo.shape[0] - 10, y + h + 18)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv.LINE_AA,
            )
        if prof_bgr is not None:
            cv.rectangle(prof_bgr, (x, y), (x + w, y + h), color, 2)

    clahe_txt = "ON" if usar_clahe else "OFF"
    cabecera = f"Kinect v1 | backend={backend} | modo={modo.upper()} | CLAHE={clahe_txt} | {fps:.1f} FPS | caras={len(detecciones)}"
    cv.rectangle(lienzo, (0, 0), (lienzo.shape[1], 28), (15, 15, 15), -1)
    cv.putText(
        lienzo,
        cabecera,
        (10, 19),
        cv.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv.LINE_AA,
    )

    if prof_bgr is not None:
        if prof_bgr.shape[0] != lienzo.shape[0]:
            prof_bgr = cv.resize(prof_bgr, (lienzo.shape[1], lienzo.shape[0]))
        cv.rectangle(prof_bgr, (0, 0), (prof_bgr.shape[1], 28), (15, 15, 15), -1)
        cv.putText(
            prof_bgr,
            "Mapa de Profundidad 3D (500-2500 mm)",
            (10, 19),
            cv.FONT_HERSHEY_SIMPLEX,
            0.52,
            (240, 240, 240),
            1,
            cv.LINE_AA,
        )
        compuesto = np.hstack([lienzo, prof_bgr])
    else:
        compuesto = lienzo

    barra = np.full((34, compuesto.shape[1], 3), 24, dtype=np.uint8)
    ayuda = "[I] IR/RGB   [C] CLAHE   [S] Guardar PNG   [Q/ESC] Salir"
    if depth_mm is None:
        ayuda += "   | 3D: instalar libfreenect (AUR) + sudo rmmod gspca_kinect"
    cv.putText(
        barra,
        ayuda,
        (10, 22),
        cv.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 220, 240),
        1,
        cv.LINE_AA,
    )
    return np.vstack([compuesto, barra])


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prueba interactiva de Microsoft Kinect v1 (IR, RGB y Profundidad 3D)."
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "v4l2", "libfreenect"),
        default="auto",
        help="Backend de captura (auto prioriza libfreenect si está disponible).",
    )
    parser.add_argument(
        "--modo",
        choices=("ir", "rgb"),
        default="ir",
        help="Modo inicial de cámara: ir (infrarrojo) o rgb.",
    )
    parser.add_argument(
        "--dispositivo",
        default=None,
        help="Ruta V4L2 explícita (ej. /dev/video1). Por defecto autodetecta Kinect.",
    )
    parser.add_argument(
        "--sin-detector",
        action="store_true",
        help="Desactiva el detector facial BlazeFace.",
    )
    parser.add_argument(
        "--sin-clahe",
        action="store_true",
        help="Desactiva CLAHE inicial en el modo infrarrojo.",
    )
    parser.add_argument(
        "--headless-frames",
        type=int,
        default=0,
        help="Si es > 0, captura N frames sin abrir ventana gráfica e imprime diagnóstico.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = construir_parser().parse_args(argv)
    usar_clahe = not args.sin_clahe

    cam = abrir_kinect(
        backend=args.backend,
        modo=args.modo,
        dispositivo_v4l2=args.dispositivo,
    )
    detector = None if args.sin_detector else _crear_detector_blazeface()

    print(
        f"[Kinect] Backend activo: {cam.backend} | Modo: {cam.modo.upper()} | "
        f"Profundidad 3D: {'SÍ' if cam.soporta_profundidad else 'NO (solo V4L2 IR/RGB)'}"
    )

    try:
        if args.headless_frames > 0:
            validos = 0
            for idx in range(args.headless_frames):
                frame, depth = cam.leer(usar_clahe=usar_clahe)
                if frame is None:
                    print(f"  Frame {idx + 1}: sin imagen")
                    continue
                validos += 1
                caras = _detectar_rostros(detector, frame)
                depth_info = (
                    f"depth={depth.shape}"
                    if depth is not None
                    else "sin depth"
                )
                extra_3d = ""
                if depth is not None and caras:
                    r3d = evaluar_antispoof_3d(depth, caras[0][0])
                    extra_3d = (
                        f" | 3D={r3d.etiqueta} "
                        f"(dist={r3d.distancia_media_mm:.0f}mm, "
                        f"std={r3d.desvio_plano_mm:.1f}mm, "
                        f"nariz={r3d.relieve_nariz_mm:+.1f}mm)"
                    )
                print(
                    f"  Frame {idx + 1}: video={frame.shape} {depth_info} | "
                    f"caras={len(caras)}{extra_3d}"
                )
            return 0 if validos > 0 else 1

        t_prev = time.perf_counter()
        fps = 0.0
        ultimo_cambio_modo = 0.0
        while True:
            frame, depth = cam.leer(usar_clahe=usar_clahe)
            if frame is None:
                time.sleep(0.02)
                continue

            ahora = time.perf_counter()
            dt = ahora - t_prev
            if dt > 0:
                fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            t_prev = ahora

            caras = _detectar_rostros(detector, frame)
            vista = _dibujar_hud(
                frame,
                depth,
                caras,
                backend=cam.backend,
                modo=cam.modo,
                usar_clahe=usar_clahe,
                fps=fps,
            )
            cv.imshow(VENTANA, vista)

            tecla = cv.waitKey(1) & 0xFF
            if tecla in (ord("q"), ord("Q"), 27):
                break
            if tecla in (ord("i"), ord("I")):
                if ahora - ultimo_cambio_modo >= 0.5:
                    ultimo_cambio_modo = ahora
                    nuevo_modo = "rgb" if cam.modo == "ir" else "ir"
                    try:
                        cam.cambiar_modo(nuevo_modo)
                        print(f"[Kinect] Modo cambiado a {nuevo_modo.upper()}")
                    except Exception as exc:
                        print(f"[Kinect] Error al cambiar a {nuevo_modo.upper()}: {exc}")
            elif tecla in (ord("c"), ord("C")):
                usar_clahe = not usar_clahe
                print(f"[Kinect] CLAHE IR: {'ON' if usar_clahe else 'OFF'}")
            elif tecla in (ord("s"), ord("S")):
                CARPETA_CAPTURAS.mkdir(parents=True, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                destino = CARPETA_CAPTURAS / f"kinect_{cam.modo}_{ts}.png"
                cv.imwrite(str(destino), vista)
                print(f"[Kinect] Captura guardada en {destino}")

        return 0
    finally:
        cam.cerrar()
        if detector is not None and hasattr(detector, "close"):
            try:
                detector.close()
            except Exception:
                pass
        if args.headless_frames == 0:
            cv.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())

