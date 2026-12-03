"""Captura y anti-spoofing 3D básico para Microsoft Kinect v1 (Xbox 360).

Soporta dos backends sin requerir dependencias externas en compilación:
1. ``v4l2`` (driver del kernel ``gspca_kinect``): funciona de inmediato en
   ``RGB`` (640x480) e ``IR`` (640x488 ``Y10B`` 10-bit big-endian).
2. ``libfreenect`` (vía ``ctypes`` sobre ``libfreenect_sync.so``): desbloquea
   profundidad 3D simultánea en milímetros y anti-spoofing 3D por relieve.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from dataclasses import dataclass
from pathlib import Path
import time

import cv2 as cv
import numpy as np

FREENECT_VIDEO_RGB = 0
FREENECT_VIDEO_IR_8BIT = 2
FREENECT_VIDEO_IR_10BIT = 3
FREENECT_DEPTH_REGISTERED = 4
FREENECT_DEPTH_MM = 5

ANCHO_KINECT = 640
ALTO_RGB_KINECT = 480
ALTO_IR_KINECT = 488
CAPAS_KINECT_VALIDAS = ("ninguna", "puntos", "profundidad")
_CLAHE_IR = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def desempaquetar_y10b(
    raw: np.ndarray,
    ancho: int = ANCHO_KINECT,
    alto: int = ALTO_IR_KINECT,
) -> np.ndarray:
    """Desempaqueta un buffer V4L2 ``Y10B`` (10-bit big-endian) a ``uint16``."""
    esperado = (ancho * alto * 10) // 8
    buf = np.asarray(raw, dtype=np.uint8).reshape(-1)
    if buf.size != esperado:
        raise ValueError(
            f"Tamaño Y10B inválido: {buf.size} bytes (esperado {esperado} para {ancho}x{alto})"
        )

    b = buf.reshape(-1, 5).astype(np.uint16)
    p0 = (b[:, 0] << 2) | (b[:, 1] >> 6)
    p1 = ((b[:, 1] & 0x3F) << 4) | (b[:, 2] >> 4)
    p2 = ((b[:, 2] & 0x0F) << 6) | (b[:, 3] >> 2)
    p3 = ((b[:, 3] & 0x03) << 8) | b[:, 4]
    return np.stack([p0, p1, p2, p3], axis=1).reshape(alto, ancho)


def normalizar_ir_a_u8(ir_u16: np.ndarray, usar_clahe: bool = True) -> np.ndarray:
    """Normaliza imagen IR de 10-16 bits a ``uint8`` para visualización y detección."""
    arr = np.asarray(ir_u16, dtype=np.float32)
    if arr.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)

    p2, p99_5 = np.percentile(arr, [2.0, 99.5])
    rango = float(p99_5 - p2)
    if rango < 1e-3:
        return np.zeros(arr.shape, dtype=np.uint8)

    escalada = np.clip((arr - float(p2)) * (255.0 / rango), 0.0, 255.0).astype(np.uint8)
    if usar_clahe:
        return _CLAHE_IR.apply(escalada)
    return escalada


def colorear_profundidad_mm(
    depth_mm: np.ndarray,
    min_mm: int = 500,
    max_mm: int = 2500,
) -> np.ndarray:
    """Convierte un mapa de profundidad en milímetros a imagen BGR ``TURBO``."""
    prof = np.asarray(depth_mm, dtype=np.float32)
    valida = (prof >= float(min_mm)) & (prof <= float(max_mm))

    rango = max(1.0, float(max_mm - min_mm))
    norm = np.clip((float(max_mm) - prof) * (255.0 / rango), 0.0, 255.0).astype(np.uint8)
    coloreada = cv.applyColorMap(norm, cv.COLORMAP_TURBO)
    coloreada[~valida] = (20, 20, 20)
    return coloreada


@dataclass
class ResultadoAntiSpoof3D:
    """Resultado de verificación geométrica 3D sobre la caja facial en milímetros."""

    es_real: bool | None
    etiqueta: str
    distancia_media_mm: float
    desvio_plano_mm: float
    relieve_nariz_mm: float
    cobertura_valida: float


def evaluar_antispoof_3d(
    depth_mm: np.ndarray,
    caja_xywh: tuple[int, int, int, int],
    *,
    min_mm: int = 450,
    max_mm: int = 2200,
    min_cobertura: float = 0.25,
    min_desvio_plano_mm: float = 8.0,
    min_relieve_nariz_mm: float = 8.0,
) -> ResultadoAntiSpoof3D:
    """Evalúa si una caja facial tiene relieve 3D real o corresponde a un plano."""
    alto_img, ancho_img = depth_mm.shape[:2]
    x, y, w, h = caja_xywh

    mx = int(round(w * 0.15))
    my = int(round(h * 0.15))
    x0 = max(0, x + mx)
    y0 = max(0, y + my)
    x1 = min(ancho_img, x + w - mx)
    y1 = min(alto_img, y + h - my)

    if x1 <= x0 or y1 <= y0:
        return ResultadoAntiSpoof3D(None, "SIN PROFUNDIDAD", 0.0, 0.0, 0.0, 0.0)

    roi = depth_mm[y0:y1, x0:x1].astype(np.float32)
    valida = (roi >= float(min_mm)) & (roi <= float(max_mm))
    cobertura = float(np.mean(valida)) if roi.size else 0.0
    n_validos = int(np.count_nonzero(valida))

    if roi.size == 0 or cobertura < min_cobertura or n_validos < 25:
        return ResultadoAntiSpoof3D(None, "SIN PROFUNDIDAD", 0.0, 0.0, 0.0, cobertura)

    z_val = roi[valida]
    dist_med = float(np.median(z_val))

    if roi.shape[0] >= 48 and roi.shape[1] >= 48 and int(np.count_nonzero(valida[::3, ::3])) >= 25:
        val_sub = valida[::3, ::3]
        z_sub = roi[::3, ::3][val_sub]
        ys_idx, xs_idx = np.nonzero(val_sub)
        ys_idx = ys_idx * 3
        xs_idx = xs_idx * 3
        z_plano = z_sub
    else:
        ys_idx, xs_idx = np.nonzero(valida)
        z_plano = z_val

    en_rango = np.abs(z_plano - dist_med) <= 180.0
    if int(np.count_nonzero(en_rango)) >= 25:
        xs_clean = xs_idx[en_rango].astype(np.float32)
        ys_clean = ys_idx[en_rango].astype(np.float32)
        z_clean = z_plano[en_rango]
    else:
        xs_clean = xs_idx.astype(np.float32)
        ys_clean = ys_idx.astype(np.float32)
        z_clean = z_plano

    matriz = np.column_stack([xs_clean, ys_clean, np.ones_like(xs_clean)])
    coef, _, _, _ = np.linalg.lstsq(matriz, z_clean, rcond=None)
    residuo = z_clean - (matriz @ coef)
    desvio_plano_mm = float(np.std(residuo))

    rh, rw = roi.shape
    ny0, ny1 = int(rh * 0.35), int(rh * 0.65)
    nx0, nx1 = int(rw * 0.35), int(rw * 0.65)
    my0, my1 = int(rh * 0.25), int(rh * 0.75)
    izq0, izq1 = int(rw * 0.05), int(rw * 0.28)
    der0, der1 = int(rw * 0.72), int(rw * 0.95)

    nariz_z = roi[ny0:ny1, nx0:nx1][valida[ny0:ny1, nx0:nx1]]
    mej_izq = roi[my0:my1, izq0:izq1][valida[my0:my1, izq0:izq1]]
    mej_der = roi[my0:my1, der0:der1][valida[my0:my1, der0:der1]]
    mejillas_z = np.concatenate([mej_izq, mej_der]) if (mej_izq.size or mej_der.size) else np.empty(0, dtype=np.float32)

    if nariz_z.size >= 5 and mejillas_z.size >= 5:
        relieve_nariz_mm = float(np.median(mejillas_z) - np.median(nariz_z))
    else:
        relieve_nariz_mm = 0.0

    es_real = (desvio_plano_mm >= min_desvio_plano_mm) and (relieve_nariz_mm >= min_relieve_nariz_mm)
    etiqueta = "REAL 3D" if es_real else "SPOOF PLANO"
    return ResultadoAntiSpoof3D(
        es_real=es_real,
        etiqueta=etiqueta,
        distancia_media_mm=dist_med,
        desvio_plano_mm=desvio_plano_mm,
        relieve_nariz_mm=relieve_nariz_mm,
        cobertura_valida=cobertura,
    )


def detectar_dispositivo_v4l2_kinect() -> str | None:
    """Busca en sysfs un dispositivo V4L2 asociado a Kinect (gspca_kinect)."""
    raiz = Path("/sys/class/video4linux")
    if not raiz.exists():
        return None
    for entrada in sorted(raiz.glob("video*")):
        archivo_nombre = entrada / "name"
        if archivo_nombre.exists():
            try:
                nombre = archivo_nombre.read_text(encoding="utf-8", errors="ignore").strip().lower()
                if "kinect" in nombre or "nui camera" in nombre:
                    return f"/dev/{entrada.name}"
            except OSError:
                pass

        archivo_uevent = entrada / "device" / "uevent"
        if archivo_uevent.exists():
            try:
                uevent = archivo_uevent.read_text(encoding="utf-8", errors="ignore").lower()
                if (
                    "driver=kinect" in uevent
                    or "45e/2ae/" in uevent
                    or "45e/2bf/" in uevent
                    or "v045ep02ae" in uevent
                    or "v045ep02bf" in uevent
                ):
                    return f"/dev/{entrada.name}"
            except OSError:
                pass
    return None


class CapturaKinectV4L2:
    """Captura RGB o IR 10-bit usando el driver V4L2 ``gspca_kinect``."""

    backend = "v4l2"
    soporta_profundidad = False

    def __init__(self, dispositivo: str | None = None, modo: str = "ir") -> None:
        self.dispositivo = dispositivo or detectar_dispositivo_v4l2_kinect()
        if not self.dispositivo:
            raise RuntimeError(
                "No se detectó cámara Kinect en /sys/class/video4linux (gspca_kinect)."
            )
        if modo not in {"ir", "rgb"}:
            raise ValueError(f"Modo inválido: {modo}")
        self.modo = modo
        self._cap: cv.VideoCapture | None = None
        self._abrir_stream()

    def _abrir_stream(self) -> None:
        cap = cv.VideoCapture(self.dispositivo, cv.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"No se pudo abrir {self.dispositivo} vía V4L2.")

        if self.modo == "ir":
            cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"Y10B"))
            cap.set(cv.CAP_PROP_CONVERT_RGB, 0)
            cap.set(cv.CAP_PROP_FRAME_WIDTH, ANCHO_KINECT)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, ALTO_IR_KINECT)
        else:
            cap.set(cv.CAP_PROP_CONVERT_RGB, 1)
            cap.set(cv.CAP_PROP_FRAME_WIDTH, ANCHO_KINECT)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, ALTO_RGB_KINECT)

        self._cap = cap

    def cambiar_modo(self, nuevo_modo: str) -> None:
        """Cambia entre modo ``ir`` y ``rgb`` reabriendo el stream V4L2."""
        if nuevo_modo not in {"ir", "rgb"}:
            raise ValueError(f"Modo inválido: {nuevo_modo}")
        if nuevo_modo == self.modo and self._cap is not None and self._cap.isOpened():
            return
        self.cerrar()
        time.sleep(0.15)
        self.modo = nuevo_modo
        self._abrir_stream()

    def leer(self, usar_clahe: bool = True) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Lee un frame BGR y retorna ``(frame_bgr, None)``."""
        if self._cap is None or not self._cap.isOpened():
            return None, None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None, None

        if self.modo == "ir":
            try:
                ir_u16 = desempaquetar_y10b(frame, ANCHO_KINECT, ALTO_IR_KINECT)
            except ValueError:
                return None, None
            ir_u8 = normalizar_ir_a_u8(ir_u16, usar_clahe=usar_clahe)
            return cv.cvtColor(ir_u8, cv.COLOR_GRAY2BGR), None

        return frame, None

    def cerrar(self) -> None:
        """Libera la captura V4L2."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def pausar(self) -> None:
        """No-op para compatibilidad con pausa en Stand-by."""
        pass


def _cargar_libfreenect_sync() -> ctypes.CDLL:
    """Localiza y configura los prototipos ABI de ``libfreenect_sync.so``."""
    candidatas: list[str] = []
    encontrada = ctypes.util.find_library("freenect_sync")
    if encontrada:
        candidatas.append(encontrada)
    candidatas.extend(
        [
            "libfreenect_sync.so",
            "/usr/lib/libfreenect_sync.so",
            "/usr/local/lib/libfreenect_sync.so",
        ]
    )

    ultimo_error: Exception | None = None
    lib: ctypes.CDLL | None = None
    for ruta in candidatas:
        try:
            lib = ctypes.CDLL(ruta)
            break
        except OSError as exc:
            ultimo_error = exc

    if lib is None:
        raise RuntimeError(
            f"libfreenect_sync.so no está disponible ({ultimo_error})."
        )

    lib.freenect_sync_get_video.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.freenect_sync_get_video.restype = ctypes.c_int

    lib.freenect_sync_get_depth.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.freenect_sync_get_depth.restype = ctypes.c_int

    lib.freenect_sync_stop.argtypes = []
    lib.freenect_sync_stop.restype = None
    return lib


class CapturaKinectLibfreenect:
    """Captura simultánea RGB/IR + Profundidad en mm vía ``libfreenect_sync.so``."""

    backend = "libfreenect"
    soporta_profundidad = True

    def __init__(self, indice: int = 0, modo: str = "ir") -> None:
        if modo not in {"ir", "rgb"}:
            raise ValueError(f"Modo inválido: {modo}")
        self.indice = indice
        self.modo = modo
        self._lib = _cargar_libfreenect_sync()

    def cambiar_modo(self, nuevo_modo: str) -> None:
        """Cambia entre ``ir`` y ``rgb`` reiniciando el hilo de ``libfreenect_sync``."""
        if nuevo_modo not in {"ir", "rgb"}:
            raise ValueError(f"Modo inválido: {nuevo_modo}")
        if nuevo_modo == self.modo:
            return
        try:
            self._lib.freenect_sync_stop()
        except Exception:
            pass
        time.sleep(0.15)
        self.modo = nuevo_modo

    def leer(self, usar_clahe: bool = True) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Lee video BGR (IR o RGB) y mapa de profundidad en milímetros."""
        video_ptr = ctypes.c_void_p()
        video_ts = ctypes.c_uint32()
        depth_ptr = ctypes.c_void_p()
        depth_ts = ctypes.c_uint32()

        fmt_video = FREENECT_VIDEO_IR_10BIT if self.modo == "ir" else FREENECT_VIDEO_RGB
        fmt_depth = FREENECT_DEPTH_MM if self.modo == "ir" else FREENECT_DEPTH_REGISTERED

        rc_v = self._lib.freenect_sync_get_video(
            ctypes.byref(video_ptr), ctypes.byref(video_ts), self.indice, fmt_video
        )
        rc_d = self._lib.freenect_sync_get_depth(
            ctypes.byref(depth_ptr), ctypes.byref(depth_ts), self.indice, fmt_depth
        )

        if rc_v != 0 or not video_ptr.value:
            return None, None

        if self.modo == "rgb":
            buf_v = ctypes.cast(video_ptr, ctypes.POINTER(ctypes.c_uint8))
            rgb = np.ctypeslib.as_array(buf_v, shape=(ALTO_RGB_KINECT, ANCHO_KINECT, 3)).copy()
            frame_bgr = cv.cvtColor(rgb, cv.COLOR_RGB2BGR)
        else:
            buf_v = ctypes.cast(video_ptr, ctypes.POINTER(ctypes.c_uint16))
            ir_raw = np.ctypeslib.as_array(buf_v, shape=(ALTO_IR_KINECT, ANCHO_KINECT)).copy()
            ir_u8 = normalizar_ir_a_u8(ir_raw[:ALTO_RGB_KINECT, :], usar_clahe=usar_clahe)
            frame_bgr = cv.cvtColor(ir_u8, cv.COLOR_GRAY2BGR)

        depth_mm: np.ndarray | None = None
        if rc_d == 0 and depth_ptr.value:
            buf_d = ctypes.cast(depth_ptr, ctypes.POINTER(ctypes.c_uint16))
            depth_mm = np.ctypeslib.as_array(buf_d, shape=(ALTO_RGB_KINECT, ANCHO_KINECT)).copy()

        return frame_bgr, depth_mm

    def cerrar(self) -> None:
        """Detiene el hilo en segundo plano de ``libfreenect_sync``."""
        try:
            self._lib.freenect_sync_stop()
        except Exception:
            pass

    def pausar(self) -> None:
        """Detiene temporalmente el hilo USB de ``libfreenect_sync`` (se reanuda en ``leer()``)."""
        self.cerrar()


def abrir_kinect(
    backend: str = "auto",
    modo: str = "ir",
    dispositivo_v4l2: str | None = None,
) -> CapturaKinectLibfreenect | CapturaKinectV4L2:
    """Abre la Kinect v1 eligiendo ``libfreenect`` si está disponible o ``v4l2``."""
    if backend not in {"auto", "v4l2", "libfreenect"}:
        raise ValueError(f"Backend inválido: {backend}")

    if backend in {"auto", "libfreenect"}:
        try:
            cam = CapturaKinectLibfreenect(modo=modo)
            frame, _ = cam.leer()
            if frame is not None:
                return cam
            cam.cerrar()
            if backend == "libfreenect":
                raise RuntimeError(
                    "libfreenect no devolvió frames (revisá 'sudo rmmod gspca_kinect' y reglas udev)."
                )
        except Exception:
            if backend == "libfreenect":
                raise

    return CapturaKinectV4L2(dispositivo=dispositivo_v4l2, modo=modo)


def _pintar_grilla_puntos(
    salida: np.ndarray,
    depth_mm: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    *,
    paso: int,
    min_mm: int,
    max_mm: int,
    alpha: float,
) -> None:
    """Superpone puntos 2x2 coloreados por profundidad en una región de ``salida``."""
    if (y1 - y0) < 3 or (x1 - x0) < 3:
        return
    sy = y0 + min(paso // 2, y1 - y0 - 2)
    sx = x0 + min(paso // 2, x1 - x0 - 2)
    d_sub = depth_mm[sy : y1 - 1 : paso, sx : x1 - 1 : paso]
    val_sub = (d_sub >= min_mm) & (d_sub <= max_mm)
    if not np.any(val_sub):
        return
    col_sub = colorear_profundidad_mm(d_sub, min_mm=min_mm, max_mm=max_mm).astype(np.float32)
    alpha_bg = 1.0 - alpha
    for dy in (0, 1):
        for dx in (0, 1):
            sub = salida[sy + dy : y1 - 1 + dy : paso, sx + dx : x1 - 1 + dx : paso]
            mezcla = (alpha_bg * sub[val_sub].astype(np.float32) + alpha * col_sub[val_sub]).astype(np.uint8)
            sub[val_sub] = mezcla


def aplicar_capa_kinect(
    frame_bgr: np.ndarray,
    depth_mm: np.ndarray | None,
    modo_capa: str = "puntos",
    *,
    cajas: list[tuple[int, int, int, int]] | None = None,
    min_mm: int = 450,
    max_mm: int = 2200,
) -> np.ndarray:
    """Superpone puntos 3D o mapa térmico de profundidad sobre ``frame_bgr``."""
    if depth_mm is None or modo_capa not in ("puntos", "profundidad"):
        return frame_bgr

    h, w = frame_bgr.shape[:2]
    if h == 0 or w == 0:
        return frame_bgr

    prof = depth_mm
    if prof.shape[:2] != (h, w):
        prof = cv.resize(prof, (w, h), interpolation=cv.INTER_NEAREST)

    salida = frame_bgr.copy()
    if modo_capa == "profundidad":
        mapa = colorear_profundidad_mm(prof, min_mm=min_mm, max_mm=max_mm)
        valida = (prof >= min_mm) & (prof <= max_mm)
        if np.any(valida):
            mezcla = cv.addWeighted(frame_bgr, 0.55, mapa, 0.45, 0.0)
            cv.copyTo(mezcla, valida.astype(np.uint8), salida)
        return salida

    _pintar_grilla_puntos(
        salida,
        prof,
        0,
        h,
        0,
        w,
        paso=12,
        min_mm=min_mm,
        max_mm=max_mm,
        alpha=0.75,
    )

    if cajas:
        for bx, by, bw, bh in cajas:
            x0 = max(0, int(bx))
            y0 = max(0, int(by))
            x1 = min(w, int(bx + bw))
            y1 = min(h, int(by + bh))
            if x1 <= x0 + 2 or y1 <= y0 + 2:
                continue
            roi = prof[y0:y1, x0:x1]
            val_roi = (roi >= min_mm) & (roi <= max_mm)
            roi_min, roi_max = min_mm, max_mm
            if int(np.count_nonzero(val_roi)) >= 10:
                med = int(round(float(np.median(roi[val_roi]))))
                roi_min = max(min_mm, med - 130)
                roi_max = min(max_mm, med + 130)
            _pintar_grilla_puntos(
                salida,
                prof,
                y0,
                y1,
                x0,
                x1,
                paso=6,
                min_mm=roi_min,
                max_mm=roi_max,
                alpha=0.85,
            )

    return salida


class AdaptadorKinectOpenCV:
    """Adaptador con interfaz tipo ``cv.VideoCapture`` para usar Kinect en el detector."""

    def __init__(
        self,
        modo: str = "rgb",
        backend: str = "auto",
        usar_clahe: bool = True,
    ) -> None:
        self._cam = abrir_kinect(backend=backend, modo=modo)
        self.usar_clahe = usar_clahe
        self.ultimo_depth_mm: np.ndarray | None = None
        self._abierto = True
        self._pausado = False

    @property
    def backend(self) -> str:
        return self._cam.backend

    @property
    def soporta_profundidad(self) -> bool:
        return self._cam.soporta_profundidad

    @property
    def modo(self) -> str:
        return self._cam.modo

    @property
    def pausado(self) -> bool:
        return self._pausado

    def isOpened(self) -> bool:
        return self._abierto

    def pausar(self) -> None:
        """Detiene el hilo USB en reposo sin cerrar el adaptador (reanuda al leer)."""
        if self._abierto and not self._pausado:
            self._cam.pausar()
            self._pausado = True

    def cambiar_modo(self, nuevo_modo: str) -> None:
        """Alterna entre ``rgb`` e ``ir`` limpiando el último mapa de profundidad."""
        self._pausado = False
        self.ultimo_depth_mm = None
        self._cam.cambiar_modo(nuevo_modo)

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Lee un frame BGR y conserva ``ultimo_depth_mm`` sincronizado."""
        if not self._abierto:
            return False, None
        self._pausado = False
        frame, depth = self._cam.leer(usar_clahe=self.usar_clahe)
        self.ultimo_depth_mm = depth
        return (frame is not None), frame

    def release(self) -> None:
        """Libera el dispositivo Kinect."""
        if self._abierto:
            self._abierto = False
            self.ultimo_depth_mm = None
            self._cam.cerrar()

