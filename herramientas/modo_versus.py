"""Modo Versus LIS: comparación directa de alineación 5p, Flip TTA y modelos ONNX.

Permite comparar cara a cara el pipeline base (FaceNet + BlazeFace) contra:
- FaceNet + alineación de 5 puntos
- FaceNet + alineación de 5 puntos + Flip TTA (espejo)
- ArcFace MobileFaceNet ONNX (w600k_mbf.onnx, 512D)
- EdgeFace-S ONNX (edgeface_s_gamma_05.onnx, 512D)
- SFace OpenCV Zoo (face_recognition_sface_2021dec.onnx, 128D)

Modos de ejecución:
1) Torneo offline sobre carpeta de fotos locales (sin subirlas al repo):
   python -m herramientas.modo_versus --carpeta datos/pruebas_locales
2) En tiempo real con webcam (y cargando datos/pruebas_locales si existen):
   python -m herramientas.modo_versus --vivo --persona Jonas
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any

import cv2 as cv
import mediapipe as mp
import numpy as np

from nucleo.alineacion import (
    alinear_rostro_5p,
    extraer_5_puntos_landmarker,
    extraer_puntos_blazeface,
)
from nucleo.comparacion import IndiceEmbeddingsRAM
from nucleo.reconocimiento import (
    ExtractorArcFaceONNX,
    ExtractorFaceNetRapido,
    ExtractorSFaceOpenCV,
    recortar_con_margen,
)

PROYECTO_DIR = Path(__file__).resolve().parent.parent
CARPETA_ONNX_DEFAULT = PROYECTO_DIR / "modelos_onnx"
CARPETA_FOTOS_DEFAULT = PROYECTO_DIR / "datos" / "pruebas_locales"
RUTA_DETECTOR_CARAS = PROYECTO_DIR / "mediapipe" / "blaze_face_short_range.tflite"
RUTA_LANDMARKER = PROYECTO_DIR / "mediapipe" / "face_landmarker.task"
EXTENSIONES_IMAGEN = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

logger = logging.getLogger(__name__)


@dataclass
class CompetidorVersus:
    clave: str
    nombre_corto: str
    extractor: Any
    usa_alineacion_5p: bool
    tamano_entrada: int
    usar_flip_tta: bool
    umbral_l2: float


@dataclass
class ResultadoTorneo:
    nombre: str
    aciertos: int
    evaluaciones: int
    precision_pct: float
    d_gen_media: float | None
    d_gen_max: float | None
    d_imp_media: float | None
    d_imp_min: float | None
    margen_medio: float | None
    cos_gen_medio: float | None
    cos_imp_medio: float | None
    latencia_ms: float


def _dist_l2_a_cos(dist_l2: float) -> float:
    return float(max(-1.0, min(1.0, 1.0 - (float(dist_l2) ** 2) / 2.0)))


def construir_competidores(
    ruta_modelos_onnx: Path = CARPETA_ONNX_DEFAULT,
    *,
    incluir_onnx: bool = True,
) -> list[CompetidorVersus]:
    """Construye la lista de extractores compartiendo instancias para ahorrar RAM."""
    facenet = ExtractorFaceNetRapido(resolucion=160)
    competidores: list[CompetidorVersus] = [
        CompetidorVersus("facenet_base", "FaceNet Base", facenet, False, 160, False, 0.68),
        CompetidorVersus("facenet_5p", "FaceNet + 5pt", facenet, True, 160, False, 0.68),
        CompetidorVersus("facenet_5p_tta", "FaceNet + 5pt + TTA", facenet, True, 160, True, 0.68),
    ]

    if not incluir_onnx:
        return competidores

    ruta_mbf = ruta_modelos_onnx / "w600k_mbf.onnx"
    if ruta_mbf.exists():
        try:
            ext_mbf = ExtractorArcFaceONNX(
                ruta_mbf, fallback_facenet=False, etiqueta_modelo="arcface_w600k_mbf"
            )
            competidores.append(
                CompetidorVersus("arcface_mbf", "ArcFace w600k_mbf", ext_mbf, True, 112, False, 1.08)
            )
        except Exception as exc:
            logger.warning("Omitiendo ArcFace w600k_mbf: %s", exc)

    ruta_edge = ruta_modelos_onnx / "edgeface_s_gamma_05.onnx"
    if ruta_edge.exists():
        try:
            ext_edge = ExtractorArcFaceONNX(
                ruta_edge, fallback_facenet=False, etiqueta_modelo="edgeface_s_gamma_05"
            )
            competidores.append(
                CompetidorVersus("edgeface_s", "EdgeFace-S ONNX", ext_edge, True, 112, False, 1.08)
            )
        except Exception as exc:
            logger.warning("Omitiendo EdgeFace-S: %s", exc)

    ruta_sface = ruta_modelos_onnx / "face_recognition_sface_2021dec.onnx"
    if ruta_sface.exists():
        try:
            ext_sf = ExtractorSFaceOpenCV(ruta_sface)
            competidores.append(
                CompetidorVersus("sface", "SFace OpenCV", ext_sf, True, 112, False, 1.12)
            )
        except Exception as exc:
            logger.warning("Omitiendo SFace OpenCV: %s", exc)

    return competidores


class DetectorAlineadorVersus:
    """Detecta el rostro principal y prepara recortes base + alineados a 112 y 160 px."""

    def __init__(
        self,
        ruta_detector: Path = RUTA_DETECTOR_CARAS,
        ruta_landmarker: Path = RUTA_LANDMARKER,
        pad_crop: float = 0.06,
    ) -> None:
        BaseOptions = mp.tasks.BaseOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        self.pad_crop = float(pad_crop)
        opts_det = mp.tasks.vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(ruta_detector)),
            running_mode=VisionRunningMode.IMAGE,
        )
        self._detector = mp.tasks.vision.FaceDetector.create_from_options(opts_det)

        self._landmarker = None
        if Path(ruta_landmarker).exists():
            opts_lm = mp.tasks.vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(ruta_landmarker)),
                running_mode=VisionRunningMode.IMAGE,
                num_faces=1,
            )
            self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(opts_lm)

    def __enter__(self) -> "DetectorAlineadorVersus":
        return self

    def __exit__(self, *args: Any) -> None:
        self.cerrar()

    def cerrar(self) -> None:
        for comp in (self._detector, self._landmarker):
            if comp is not None and hasattr(comp, "close"):
                try:
                    comp.close()
                except Exception:
                    pass

    def analizar(self, frame_bgr: np.ndarray | None) -> dict[str, Any] | None:
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        fh, fw = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(cv.cvtColor(frame_bgr, cv.COLOR_BGR2RGB))
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        res_det = self._detector.detect(mp_img)
        detecciones = getattr(res_det, "detections", None) or []
        if not detecciones:
            return None

        det = max(
            detecciones,
            key=lambda d: int(d.bounding_box.width) * int(d.bounding_box.height),
        )
        bb = det.bounding_box
        x = max(0, int(bb.origin_x))
        y = max(0, int(bb.origin_y))
        w = min(fw - x, int(bb.width))
        h = min(fh - y, int(bb.height))
        if w <= 0 or h <= 0:
            return None

        recorte_base = recortar_con_margen(frame_bgr, x, y, w, h, margen_pct=self.pad_crop)
        if recorte_base is None:
            return None

        puntos = None
        es_5p = False
        if self._landmarker is not None:
            res_lm = self._landmarker.detect(mp_img)
            mallas = getattr(res_lm, "face_landmarks", None) or []
            if mallas:
                puntos = extraer_5_puntos_landmarker(mallas[0], fw, fh)
                es_5p = puntos is not None

        if puntos is None:
            puntos = extraer_puntos_blazeface(det, fw, fh)
            es_5p = False

        al_160 = alinear_rostro_5p(frame_bgr, puntos, 160) if puntos is not None else None
        al_112 = alinear_rostro_5p(frame_bgr, puntos, 112) if puntos is not None else None

        return {
            "bbox": (x, y, w, h),
            "recorte_base": recorte_base,
            "recorte_160": al_160 if al_160 is not None else cv.resize(recorte_base, (160, 160)),
            "recorte_112": al_112 if al_112 is not None else cv.resize(recorte_base, (112, 112)),
            "puntos": puntos,
            "es_5p": es_5p,
        }


def extraer_embedding_competidor(
    comp: CompetidorVersus,
    deteccion: dict[str, Any],
    *,
    tta_global: bool = False,
) -> tuple[np.ndarray | None, float]:
    """Ejecuta el extractor de un competidor sobre el recorte apropiado y mide ms."""
    if comp.usa_alineacion_5p:
        recorte = deteccion["recorte_112"] if comp.tamano_entrada == 112 else deteccion["recorte_160"]
    else:
        recorte = deteccion["recorte_base"]

    usar_tta = bool(comp.usar_flip_tta or tta_global)
    t0 = time.perf_counter()
    emb = comp.extractor.generar_embedding(recorte, usar_flip_tta=usar_tta)
    ms = (time.perf_counter() - t0) * 1000.0
    return emb, ms


def cargar_embeddings_carpeta(
    ruta_carpeta: Path,
    competidores: list[CompetidorVersus],
    detector: DetectorAlineadorVersus,
) -> dict[str, Any]:
    """Extrae embeddings de todas las imágenes organizadas por subcarpeta/<Nombre>."""
    if not ruta_carpeta.exists():
        return {
            "por_competidor": {c.clave: {} for c in competidores},
            "latencias_ms": {c.clave: [] for c in competidores},
            "total_fotos": 0,
            "sin_rostro": [],
        }

    por_comp: dict[str, dict[str, list[np.ndarray]]] = {c.clave: {} for c in competidores}
    latencias: dict[str, list[float]] = {c.clave: [] for c in competidores}
    total_fotos = 0
    sin_rostro: list[str] = []

    subcarpetas = sorted(p for p in ruta_carpeta.iterdir() if p.is_dir() and not p.name.startswith("."))
    for carpeta_persona in subcarpetas:
        nombre = carpeta_persona.name.strip()
        imagenes = sorted(
            f for f in carpeta_persona.iterdir() if f.is_file() and f.suffix.lower() in EXTENSIONES_IMAGEN
        )
        for ruta_img in imagenes:
            bgr = cv.imread(str(ruta_img))
            if bgr is None or bgr.size == 0:
                continue
            total_fotos += 1
            det = detector.analizar(bgr)
            if det is None:
                sin_rostro.append(f"{nombre}/{ruta_img.name}")
                continue
            for comp in competidores:
                emb, ms = extraer_embedding_competidor(comp, det)
                if emb is not None:
                    por_comp[comp.clave].setdefault(nombre, []).append(emb)
                    latencias[comp.clave].append(ms)

    return {
        "por_competidor": por_comp,
        "latencias_ms": latencias,
        "total_fotos": total_fotos,
        "sin_rostro": sin_rostro,
    }


def evaluar_carpeta_fotos(
    ruta_carpeta: Path,
    competidores: list[CompetidorVersus] | None = None,
    detector: DetectorAlineadorVersus | None = None,
) -> dict[str, Any]:
    """Evalúa todos los competidores en torneo Leave-One-Out sobre la carpeta de fotos."""
    comps = competidores if competidores is not None else construir_competidores()
    if detector is None:
        with DetectorAlineadorVersus() as det_local:
            carga = cargar_embeddings_carpeta(Path(ruta_carpeta), comps, det_local)
    else:
        carga = cargar_embeddings_carpeta(Path(ruta_carpeta), comps, detector)

    resultados: list[ResultadoTorneo] = []
    for comp in comps:
        galeria = carga["por_competidor"][comp.clave]
        lats = carga["latencias_ms"][comp.clave]
        lat_media = round(float(np.mean(lats)), 2) if lats else 0.0

        aciertos = 0
        evals = 0
        dists_gen: list[float] = []
        dists_imp: list[float] = []
        margenes: list[float] = []

        personas = sorted(galeria.keys())
        for nombre, vecs in galeria.items():
            if len(vecs) >= 2:
                for idx_q, q in enumerate(vecs):
                    otras_vecs = [v for i, v in enumerate(vecs) if i != idx_q]
                    sub_gal = {k: list(v) for k, v in galeria.items() if k != nombre}
                    sub_gal[nombre] = otras_vecs
                    indice = IndiceEmbeddingsRAM(sub_gal)
                    res = indice.consultar(q, umbral=comp.umbral_l2, metodo="minimo", margen_separacion=0.0)
                    evals += 1
                    if res["candidato_mas_cercano"] == nombre:
                        aciertos += 1
                    sub_solo_persona = IndiceEmbeddingsRAM({nombre: otras_vecs})
                    d_gen = float(sub_solo_persona.consultar(q, umbral=9.9, metodo="minimo")["distancia"])
                    dists_gen.append(d_gen)

                    if len(personas) > 1:
                        solo_otros = {k: list(v) for k, v in galeria.items() if k != nombre}
                        d_imp = float(IndiceEmbeddingsRAM(solo_otros).consultar(q, umbral=9.9, metodo="minimo")["distancia"])
                        dists_imp.append(d_imp)
                        margenes.append(d_imp - d_gen)
            elif len(personas) > 1:
                solo_otros = {k: list(v) for k, v in galeria.items() if k != nombre}
                d_imp = float(IndiceEmbeddingsRAM(solo_otros).consultar(vecs[0], umbral=9.9, metodo="minimo")["distancia"])
                dists_imp.append(d_imp)

        prec = (100.0 * aciertos / evals) if evals else 0.0
        d_gen_med = float(np.mean(dists_gen)) if dists_gen else None
        d_imp_med = float(np.mean(dists_imp)) if dists_imp else None

        resultados.append(
            ResultadoTorneo(
                nombre=comp.nombre_corto,
                aciertos=aciertos,
                evaluaciones=evals,
                precision_pct=round(prec, 1),
                d_gen_media=round(d_gen_med, 3) if d_gen_med is not None else None,
                d_gen_max=round(float(np.max(dists_gen)), 3) if dists_gen else None,
                d_imp_media=round(d_imp_med, 3) if d_imp_med is not None else None,
                d_imp_min=round(float(np.min(dists_imp)), 3) if dists_imp else None,
                margen_medio=round(float(np.mean(margenes)), 3) if margenes else None,
                cos_gen_medio=round(_dist_l2_a_cos(d_gen_med), 3) if d_gen_med is not None else None,
                cos_imp_medio=round(_dist_l2_a_cos(d_imp_med), 3) if d_imp_med is not None else None,
                latencia_ms=lat_media,
            )
        )

    return {
        "total_fotos": carga["total_fotos"],
        "sin_rostro": carga["sin_rostro"],
        "personas": sorted({k for gal in carga["por_competidor"].values() for k in gal.keys()}),
        "resultados": resultados,
    }


def formatear_tabla_torneo(resumen: dict[str, Any]) -> str:
    """Formatea en tabla Markdown comparativa los resultados del torneo por carpeta."""
    enc = (
        "| Motor | Top-1 LOO | d_gen med (max) | d_imp med (min) | Margen (d_imp - d_gen) | cos gen / imp | Latencia |\n"
        "|---|:---:|:---:|:---:|:---:|:---:|---:|"
    )
    filas = [enc]
    for r in resumen["resultados"]:
        top1 = f"{r.aciertos}/{r.evaluaciones} ({r.precision_pct:.1f}%)" if r.evaluaciones else "-"
        dg = f"{r.d_gen_media:.3f} ({r.d_gen_max:.3f})" if r.d_gen_media is not None else "-"
        di = f"{r.d_imp_media:.3f} ({r.d_imp_min:.3f})" if r.d_imp_media is not None else "-"
        marg = f"{r.margen_medio:+.3f}" if r.margen_medio is not None else "-"
        cos_txt = (
            f"{r.cos_gen_medio:.3f} / {r.cos_imp_medio:.3f}"
            if (r.cos_gen_medio is not None and r.cos_imp_medio is not None)
            else "-"
        )
        filas.append(f"| {r.nombre} | {top1} | {dg} | {di} | **{marg}** | {cos_txt} | {r.latencia_ms:.1f} ms |")
    return "\n".join(filas)


def _dibujar_panel_versus(
    frame_bgr: np.ndarray,
    det: dict[str, Any] | None,
    competidores: list[CompetidorVersus],
    ultimas_evals: dict[str, dict[str, Any]],
    total_personas: int,
    tta_global: bool,
    persona_rapida: str,
    banner: str,
) -> np.ndarray:
    cam_w, cam_h = 640, 480
    panel_w = 540
    canvas = np.full((cam_h, cam_w + panel_w, 3), (22, 16, 12), dtype=np.uint8)

    video = cv.resize(frame_bgr, (cam_w, cam_h))
    fh, fw = frame_bgr.shape[:2]
    sx, sy = cam_w / float(fw), cam_h / float(fh)

    if det is not None:
        bx, by, bw, bh = det["bbox"]
        cv.rectangle(
            video,
            (int(bx * sx), int(by * sy)),
            (int((bx + bw) * sx), int((by + bh) * sy)),
            (16, 210, 120),
            2,
        )
        if det["puntos"] is not None:
            col_pt = (0, 240, 160) if det["es_5p"] else (0, 200, 255)
            for px, py in det["puntos"]:
                cv.circle(video, (int(px * sx), int(py * sy)), 4, col_pt, -1, cv.LINE_AA)
        mini = det["recorte_112"]
        video[12:124, cam_w - 124 : cam_w - 12] = mini
        cv.rectangle(video, (cam_w - 124, 12), (cam_w - 12, 124), (244, 130, 50), 1)
        cv.putText(video, "5-PT 112px", (cam_w - 118, 138), cv.FONT_HERSHEY_SIMPLEX, 0.40, (244, 180, 90), 1)

    canvas[:, :cam_w] = video

    # Panel lateral Versus
    x0 = cam_w + 14
    cv.putText(canvas, "MODO VERSUS LIS // TIEMPO REAL", (x0, 28), cv.FONT_HERSHEY_SIMPLEX, 0.58, (255, 165, 65), 2, cv.LINE_AA)
    sub_hdr = f"Perfiles: {total_personas} | Flip TTA Global: {'ON' if tta_global else 'OFF'} | Alta rapida: {persona_rapida}"
    cv.putText(canvas, sub_hdr, (x0, 50), cv.FONT_HERSHEY_SIMPLEX, 0.40, (195, 205, 220), 1, cv.LINE_AA)
    cv.line(canvas, (cam_w, 60), (cam_w + panel_w, 60), (70, 55, 45), 1)

    y_card = 72
    alto_card = 62
    for comp in competidores:
        ev = ultimas_evals.get(comp.clave, {})
        rec = bool(ev.get("reconocido", False))
        nom = str(ev.get("nombre", "Sin enrolar" if total_personas == 0 else "Desconocido"))
        dist = ev.get("distancia")
        d2 = ev.get("distancia_segundo")
        marg = ev.get("margen")
        ms = ev.get("ms", 0.0)

        col_borde = (16, 200, 120) if rec else ((70, 75, 220) if total_personas > 0 and dist is not None else (110, 100, 90))
        cv.rectangle(canvas, (x0, y_card), (cam_w + panel_w - 14, y_card + alto_card - 6), (34, 24, 18), -1)
        cv.rectangle(canvas, (x0, y_card), (cam_w + panel_w - 14, y_card + alto_card - 6), col_borde, 1)

        tta_tag = " [TTA]" if (comp.usar_flip_tta or tta_global) else ""
        cv.putText(canvas, f"{comp.nombre_corto}{tta_tag}", (x0 + 8, y_card + 18), cv.FONT_HERSHEY_SIMPLEX, 0.46, (245, 245, 250), 1, cv.LINE_AA)
        cv.putText(canvas, f"{ms:.1f} ms | u<{comp.umbral_l2:.2f}", (cam_w + panel_w - 155, y_card + 18), cv.FONT_HERSHEY_SIMPLEX, 0.40, (175, 190, 210), 1, cv.LINE_AA)

        if dist is not None and dist < 9.0:
            cos_val = _dist_l2_a_cos(float(dist))
            d2_txt = f"2do:{d2:.2f}" if d2 is not None else "2do:-"
            m_txt = f"M:{marg:+.2f}" if marg is not None else "M:-"
            res_txt = f"{nom[:15]} | d:{dist:.3f} (cos:{cos_val:.2f}) | {d2_txt} {m_txt}"
            ratio = min(1.0, max(0.0, 1.0 - float(dist) / (comp.umbral_l2 * 1.4)))
            ancho_bar = int((panel_w - 44) * ratio)
            cv.rectangle(canvas, (x0 + 8, y_card + 44), (x0 + panel_w - 36, y_card + 50), (50, 42, 36), -1)
            cv.rectangle(canvas, (x0 + 8, y_card + 44), (x0 + 8 + ancho_bar, y_card + 50), col_borde, -1)
        else:
            res_txt = nom
        cv.putText(canvas, res_txt, (x0 + 8, y_card + 37), cv.FONT_HERSHEY_SIMPLEX, 0.42, col_borde, 1, cv.LINE_AA)
        y_card += alto_card

    pie = "[ESPACIO] Enrolar rostro  |  [T] Toggle TTA  |  [R] Limpiar  |  [Q] Salir"
    cv.rectangle(canvas, (0, cam_h - 28), (cam_w + panel_w, cam_h), (14, 10, 8), -1)
    msg_final = banner if banner else pie
    cv.putText(canvas, msg_final, (12, cam_h - 9), cv.FONT_HERSHEY_SIMPLEX, 0.43, (230, 235, 245), 1, cv.LINE_AA)
    return canvas


def ejecutar_versus_vivo(
    carpeta_fotos: Path | None = CARPETA_FOTOS_DEFAULT,
    camara: int | str = 0,
    persona_rapida: str = "Jonas",
) -> None:
    """Abre ventana en tiempo real con webcam mostrando todos los motores lado a lado."""
    comps = construir_competidores()
    tta_global = False
    banner = ""
    banner_hasta = 0.0

    with DetectorAlineadorVersus() as detector:
        galerias: dict[str, dict[str, list[np.ndarray]]] = {c.clave: {} for c in comps}
        if carpeta_fotos and Path(carpeta_fotos).exists():
            carga = cargar_embeddings_carpeta(Path(carpeta_fotos), comps, detector)
            galerias = carga["por_competidor"]
            n_perfiles = len(galerias[comps[0].clave]) if comps else 0
            logger.info("Cargados %d perfiles previos desde %s", n_perfiles, carpeta_fotos)

        indices: dict[str, IndiceEmbeddingsRAM] = {c.clave: IndiceEmbeddingsRAM(galerias[c.clave]) for c in comps}

        fuente = int(camara) if str(camara).isdigit() else str(camara)
        cap = cv.VideoCapture(fuente)
        if not cap.isOpened():
            raise RuntimeError(f"No se pudo abrir la cámara {camara}.")

        frame_idx = 0
        ultimas_evals: dict[str, dict[str, Any]] = {}
        ultima_det: dict[str, Any] | None = None

        try:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                frame = cv.flip(frame, 1)
                frame_idx += 1

                if frame_idx % 4 == 1:
                    ultima_det = detector.analizar(frame)
                    if ultima_det is not None:
                        for comp in comps:
                            emb, ms = extraer_embedding_competidor(comp, ultima_det, tta_global=tta_global)
                            if emb is not None:
                                res = indices[comp.clave].consultar(
                                    emb,
                                    umbral=comp.umbral_l2,
                                    metodo="minimo",
                                    margen_separacion=0.04,
                                )
                                res["ms"] = ms
                                ultimas_evals[comp.clave] = res
                    else:
                        ultimas_evals.clear()

                total_personas = max((idx.total_personas for idx in indices.values()), default=0)
                banner_activo = banner if time.time() < banner_hasta else ""
                lienzo = _dibujar_panel_versus(
                    frame, ultima_det, comps, ultimas_evals, total_personas, tta_global, persona_rapida, banner_activo
                )
                cv.imshow("LIS Modo Versus — Tiempo Real", lienzo)

                tecla = cv.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27):
                    break
                if tecla == ord("t"):
                    tta_global = not tta_global
                    banner = f"Flip TTA Global {'ACTIVADO' if tta_global else 'DESACTIVADO'}"
                    banner_hasta = time.time() + 2.5
                elif tecla == ord("r"):
                    galerias = {c.clave: {} for c in comps}
                    indices = {c.clave: IndiceEmbeddingsRAM({}) for c in comps}
                    banner = "Galeria en vivo vaciada (solo RAM)."
                    banner_hasta = time.time() + 2.5
                elif tecla in (ord(" "), ord("e")):
                    det_snap = detector.analizar(frame)
                    if det_snap is not None:
                        nombre_dest = persona_rapida
                        if tecla == ord("e"):
                            ingresado = input(f"Nombre a enrolar [{persona_rapida}]: ").strip()
                            if ingresado:
                                nombre_dest = ingresado
                        for comp in comps:
                            emb_snap, _ = extraer_embedding_competidor(comp, det_snap, tta_global=tta_global)
                            if emb_snap is not None:
                                galerias[comp.clave].setdefault(nombre_dest, []).append(emb_snap)
                                indices[comp.clave] = IndiceEmbeddingsRAM(galerias[comp.clave])
                        n_m = len(galerias[comps[0].clave].get(nombre_dest, []))
                        banner = f"Enrolado '{nombre_dest}' (#{n_m} muestra/s) en {len(comps)} motores"
                        banner_hasta = time.time() + 3.0
                    else:
                        banner = "No se detecto rostro para enrolar."
                        banner_hasta = time.time() + 2.5
        finally:
            cap.release()
            cv.destroyAllWindows()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Modo Versus LIS (Alineación 5p, Flip TTA y modelos ONNX)")
    parser.add_argument("--carpeta", type=Path, default=CARPETA_FOTOS_DEFAULT, help="Carpeta con subcarpetas Nombre/*.jpg")
    parser.add_argument("--vivo", action="store_true", help="Abre la webcam comparando motores en tiempo real.")
    parser.add_argument("--camara", default="0", help="Índice o stream de cámara para --vivo.")
    parser.add_argument("--persona", default="Jonas", help="Nombre usado al presionar ESPACIO en --vivo.")
    args = parser.parse_args()

    if args.vivo:
        ejecutar_versus_vivo(carpeta_fotos=args.carpeta, camara=args.camara, persona_rapida=args.persona)
        return

    resumen = evaluar_carpeta_fotos(args.carpeta)
    print(f"=== Torneo Modo Versus LIS ({args.carpeta}) ===")
    print(f"Personas detectadas: {len(resumen['personas'])} | Fotos leídas: {resumen['total_fotos']}")
    if resumen["sin_rostro"]:
        print(f"Fotos sin rostro detectado ({len(resumen['sin_rostro'])}): {resumen['sin_rostro']}")
    if resumen["total_fotos"] == 0:
        print(f"\nTodavía no hay fotos en {args.carpeta}.")
        print(f"Creá subcarpetas ej. {args.carpeta}/Amigo1/foto1.jpg o ejecutá con --vivo.")
        return
    print("\n" + formatear_tabla_torneo(resumen))


if __name__ == "__main__":
    main()
