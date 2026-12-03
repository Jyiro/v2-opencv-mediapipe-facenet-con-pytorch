"""Estimación de la pose de la cabeza y guía de enrolamiento por poses."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

IDX_NARIZ = 1
IDX_BORDE_IZQ_IMAGEN = 234
IDX_BORDE_DER_IMAGEN = 454
IDX_FRENTE = 10
IDX_MENTON = 152

PITCH_GRADOS_POR_UNIDAD = 110.0
RAZON_VERTICAL_NEUTRA = 0.64


@dataclass(frozen=True)
class PoseCabeza:
    yaw: float
    pitch: float


class EstimadorPose:
    """Convierte landmarks normalizados en yaw/pitch aproximados (en grados)."""

    def __init__(self, espejo: bool = True) -> None:
        self.espejo = espejo
        self.base_vertical: float | None = None

    def _razon_vertical(self, landmarks: Sequence[Any]) -> float:
        frente = landmarks[IDX_FRENTE].y
        menton = landmarks[IDX_MENTON].y
        alto = max(menton - frente, 1e-6)
        return (landmarks[IDX_NARIZ].y - frente) / alto

    def fijar_referencia_frontal(self, landmarks: Sequence[Any]) -> None:
        """Define la referencia vertical de mirada al frente propia del usuario."""
        razon = self._razon_vertical(landmarks)
        # Acotar la referencia para que si el usuario estaba algo inclinado no arruine las poses arriba/abajo
        self.base_vertical = max(0.56, min(0.70, razon))

    def reiniciar(self) -> None:
        self.base_vertical = None

    def estimar(self, landmarks: Sequence[Any] | None) -> PoseCabeza | None:
        if not landmarks or len(landmarks) <= max(IDX_BORDE_DER_IMAGEN, IDX_MENTON):
            return None
        x_izq = landmarks[IDX_BORDE_IZQ_IMAGEN].x
        x_der = landmarks[IDX_BORDE_DER_IMAGEN].x
        ancho = x_der - x_izq
        if ancho <= 1e-6:
            return None

        desplazamiento = 2.0 * ((landmarks[IDX_NARIZ].x - x_izq) / ancho - 0.5)
        yaw_imagen = math.degrees(math.asin(max(-1.0, min(1.0, desplazamiento))))
        yaw = yaw_imagen if self.espejo else -yaw_imagen

        razon = self._razon_vertical(landmarks)
        base = self.base_vertical if self.base_vertical is not None else RAZON_VERTICAL_NEUTRA
        pitch = -(razon - base) * PITCH_GRADOS_POR_UNIDAD
        return PoseCabeza(yaw=float(yaw), pitch=float(pitch))


@dataclass(frozen=True)
class PasoPose:
    clave: str
    instruccion: str
    yaw: tuple[float, float]
    pitch: tuple[float, float]


# Rangos suaves y naturales donde ambos ojos y la nariz permanecen bien visibles para FaceNet
POSES_5: tuple[PasoPose, ...] = (
    PasoPose("frente", "Mirada al frente", (-12.0, 12.0), (-14.0, 16.0)),
    PasoPose("derecha", "Giro leve a la derecha", (10.0, 28.0), (-18.0, 18.0)),
    PasoPose("izquierda", "Giro leve a la izquierda", (-28.0, -10.0), (-18.0, 18.0)),
    PasoPose("arriba", "Mentón levemente arriba", (-15.0, 15.0), (5.0, 22.0)),
    PasoPose("abajo", "Mentón levemente abajo", (-15.0, 15.0), (-20.0, -4.0)),
)
POSES_3: tuple[PasoPose, ...] = POSES_5[:3]


def pasos_para(cantidad: int) -> tuple[PasoPose, ...]:
    return POSES_3 if int(cantidad) <= 3 else POSES_5


@dataclass
class ResultadoGuia:
    indice: int
    total: int
    clave: str
    instruccion: str
    mensaje: str
    coincide: bool
    progreso_sostener: float
    capturar: bool = False
    completado: bool = False
    hechas: list[str] = field(default_factory=list)


class GuiaDePoses:
    """Máquina de estados: solicita una pose, verifica estabilidad y captura automáticamente."""

    def __init__(
        self,
        pasos: Sequence[PasoPose] = POSES_5,
        sostener_seg: float = 0.5,
        aviso_seg: float = 8.0,
        reloj: Callable[[], float] = time.monotonic,
    ) -> None:
        self.pasos = tuple(pasos)
        self.sostener_seg = sostener_seg
        self.aviso_seg = aviso_seg
        self._reloj = reloj
        self.indice = 0
        self._desde_coincide: float | None = None
        self._inicio_paso = self._reloj()
        self.hechas: list[str] = []

    @property
    def completado(self) -> bool:
        return self.indice >= len(self.pasos)

    @property
    def paso_actual(self) -> PasoPose | None:
        return None if self.completado else self.pasos[self.indice]

    @staticmethod
    def _dentro(valor: float, rango: tuple[float, float]) -> bool:
        return rango[0] <= valor <= rango[1]

    def _pista_de_movimiento(self, paso: PasoPose, pose: PoseCabeza) -> str:
        if paso.clave == "frente":
            if not self._dentro(pose.yaw, paso.yaw):
                return "Gire levemente hacia la derecha." if pose.yaw < paso.yaw[0] else "Gire levemente hacia la izquierda."
            if not self._dentro(pose.pitch, paso.pitch):
                return "Eleve ligeramente el mentón." if pose.pitch < paso.pitch[0] else "Baje ligeramente el mentón."
            return "Mantenga el rostro centrado hacia la cámara."

        if paso.clave == "derecha":
            if pose.yaw < paso.yaw[0]:
                return "Gire la cabeza suavemente hacia la derecha."
            if pose.yaw > paso.yaw[1]:
                return "Gire un poco menos hacia la derecha."
            return "Mantenga el mentón nivelado."

        if paso.clave == "izquierda":
            if pose.yaw > paso.yaw[1]:
                return "Gire la cabeza suavemente hacia la izquierda."
            if pose.yaw < paso.yaw[0]:
                return "Gire un poco menos hacia la izquierda."
            return "Mantenga el mentón nivelado."

        if paso.clave == "arriba":
            if pose.pitch < paso.pitch[0]:
                return "Levante apenas el mentón."
            if pose.pitch > paso.pitch[1]:
                return "No levante tanto el mentón."
            return "Centre el rostro horizontalmente."

        if paso.clave == "abajo":
            if pose.pitch > paso.pitch[1]:
                return "Incline apenas el mentón hacia abajo."
            if pose.pitch < paso.pitch[0]:
                return "Levante un poco la mirada (no baje tanto)."
            return "Centre el rostro horizontalmente."

        return paso.instruccion

    def actualizar(self, pose: PoseCabeza | None, calidad_ok: bool = True, motivo_calidad: str = "") -> ResultadoGuia:
        ahora = self._reloj()
        paso = self.paso_actual
        total = len(self.pasos)

        if paso is None:
            return ResultadoGuia(total, total, "fin", "Completado", "Enrolamiento completado con éxito.", True, 1.0, False, True, list(self.hechas))

        if pose is None:
            self._desde_coincide = None
            return ResultadoGuia(
                self.indice, total, paso.clave, paso.instruccion,
                "Rostro no detectado: colóquese frente a la cámara.", False, 0.0, hechas=list(self.hechas),
            )

        en_pose = self._dentro(pose.yaw, paso.yaw) and self._dentro(pose.pitch, paso.pitch)
        if en_pose and calidad_ok:
            if self._desde_coincide is None:
                self._desde_coincide = ahora
            sostenido = ahora - self._desde_coincide
            progreso = min(1.0, sostenido / max(self.sostener_seg, 1e-6))
            if sostenido >= self.sostener_seg:
                self.hechas.append(paso.clave)
                self.indice += 1
                self._desde_coincide = None
                self._inicio_paso = ahora
                if self.completado:
                    return ResultadoGuia(
                        self.indice, total, "fin", "Completado", "Enrolamiento completado con éxito.", True, 1.0, True, True, list(self.hechas)
                    )
                siguiente = self.pasos[self.indice]
                return ResultadoGuia(
                    self.indice, total, siguiente.clave, siguiente.instruccion,
                    f"Muestra registrada. Ahora: {siguiente.instruccion}.", False, 0.0, True, False, list(self.hechas),
                )
            return ResultadoGuia(
                self.indice, total, paso.clave, paso.instruccion, "Mantenga la posición...", True, progreso,
                hechas=list(self.hechas),
            )

        self._desde_coincide = None
        if en_pose and not calidad_ok:
            mensaje = motivo_calidad or "Ajuste el encuadre o la iluminación."
        else:
            mensaje = self._pista_de_movimiento(paso, pose)
        return ResultadoGuia(
            self.indice, total, paso.clave, paso.instruccion, mensaje, False, 0.0, hechas=list(self.hechas)
        )


ETIQUETAS_SECTOR_CORTO: dict[str, str] = {
    "frente": "CENTRO",
    "derecha": "DER",
    "izquierda": "IZQ",
    "arriba": "ARRIBA",
    "abajo": "ABAJO",
}

ETIQUETAS_SECTOR_FALTA: dict[str, str] = {
    "frente": "Mirar al centro",
    "derecha": "Girar a la derecha",
    "izquierda": "Girar a la izquierda",
    "arriba": "Mirar un poco arriba",
    "abajo": "Mirar un poco abajo",
}


@dataclass(frozen=True)
class EstadoVerificacion3D:
    """Verificación en vivo de distancia, densidad de puntos y volumen 3D Kinect."""

    tiene_profundidad: bool
    ok: bool
    distancia_ok: bool
    puntos_ok: bool
    es_3d_real: bool
    distancia_cm: float | None
    cobertura_pct: int
    mensaje: str

    def a_dict(self) -> dict[str, Any]:
        return {
            "tiene_profundidad": self.tiene_profundidad,
            "ok": self.ok,
            "distancia_ok": self.distancia_ok,
            "puntos_ok": self.puntos_ok,
            "es_3d_real": self.es_3d_real,
            "distancia_cm": self.distancia_cm,
            "cobertura_pct": self.cobertura_pct,
            "mensaje": self.mensaje,
        }


def evaluar_verificacion_3d_enrolamiento(
    res_3d: Any | None,
    *,
    sector: str | None = None,
    min_cm: float = 55.0,
    max_cm: float = 115.0,
    min_cobertura: float = 0.40,
    min_desvio_lateral_mm: float = 6.0,
) -> EstadoVerificacion3D:
    """Valida si la Kinect está leyendo puntos 3D confiables a buena distancia."""
    if res_3d is None:
        return EstadoVerificacion3D(
            tiene_profundidad=False,
            ok=True,
            distancia_ok=True,
            puntos_ok=True,
            es_3d_real=True,
            distancia_cm=None,
            cobertura_pct=0,
            mensaje="",
        )

    cobertura = float(getattr(res_3d, "cobertura_valida", 0.0))
    dist_mm = float(getattr(res_3d, "distancia_media_mm", 0.0))
    desvio_mm = float(getattr(res_3d, "desvio_plano_mm", 0.0))
    es_real = getattr(res_3d, "es_real", None)

    cobertura_pct = int(round(max(0.0, min(1.0, cobertura)) * 100))
    dist_cm = round(dist_mm / 10.0, 1) if dist_mm > 0.0 else None

    puntos_ok = (cobertura >= min_cobertura) and (dist_mm > 0.0)
    distancia_ok = (dist_cm is not None) and (min_cm <= dist_cm <= max_cm)
    es_lateral = sector in ("derecha", "izquierda", "arriba", "abajo")
    es_3d_real = (es_real is True) or (es_lateral and desvio_mm >= min_desvio_lateral_mm)
    ok = puntos_ok and distancia_ok and es_3d_real

    if not puntos_ok:
        mensaje = f"Puntos 3D insuficientes ({cobertura_pct}%): ubíquese frente a la Kinect (60-110 cm)."
    elif not distancia_ok:
        if dist_cm is not None and dist_cm < min_cm:
            mensaje = f"Muy cerca ({dist_cm:.0f} cm): aléjese un paso (óptimo 60-110 cm)."
        else:
            dist_txt = f"{dist_cm:.0f} cm" if dist_cm is not None else "sin lectura"
            mensaje = f"Muy lejos ({dist_txt}): acérquese a la Kinect (óptimo 60-110 cm)."
    elif not es_3d_real:
        if not es_lateral:
            mensaje = "Sin relieve 3D frontal real: muestre su rostro real (no fotos/pantallas)."
        else:
            mensaje = f"Superficie plana ({desvio_mm:.1f} mm): muestre rostro 3D real."
    else:
        mensaje = f"Kinect 3D OK · {dist_cm:.0f} cm · Puntos {cobertura_pct}%"

    return EstadoVerificacion3D(
        tiene_profundidad=True,
        ok=ok,
        distancia_ok=distancia_ok,
        puntos_ok=puntos_ok,
        es_3d_real=es_3d_real,
        distancia_cm=dist_cm,
        cobertura_pct=cobertura_pct,
        mensaje=mensaje,
    )


@dataclass
class ResultadoBarridoLibre:
    """Estado frame a frame del enrolamiento continuo en círculo estilo Face ID."""

    hechas: list[str]
    pendientes: list[str]
    sectores_objetivo: list[str]
    sector_activo: str | None
    sector_captura: str | None
    capturar: bool
    sector_recien_completado: bool
    completado: bool
    coincide: bool
    progreso_total: float
    instruccion: str
    mensaje: str
    verificacion_3d: EstadoVerificacion3D


class GuiaBarridoLibre3D:
    """Guía continua sin orden fijo: captura el mejor frame de cada sector facial."""

    def __init__(self, cantidad: int = 5, frames_por_sector: int = 3) -> None:
        self.sectores_objetivo: tuple[str, ...] = (
            ("frente", "derecha", "izquierda")
            if int(cantidad) <= 3
            else ("frente", "derecha", "izquierda", "arriba", "abajo")
        )
        self.frames_por_sector = max(1, int(frames_por_sector))
        self.conteos: dict[str, int] = {s: 0 for s in self.sectores_objetivo}
        self.mejor_calidad: dict[str, float] = {s: -1.0 for s in self.sectores_objetivo}
        self.hechas: list[str] = []

    def clasificar_sector(self, pose: PoseCabeza) -> str | None:
        """Asigna un ángulo de cabeza a un sector amplio y tolerante."""
        if 14.0 <= pose.yaw <= 52.0:
            return "derecha"
        if -52.0 <= pose.yaw <= -14.0:
            return "izquierda"
        if "arriba" in self.sectores_objetivo and abs(pose.yaw) <= 18.0 and 7.0 <= pose.pitch <= 32.0:
            return "arriba"
        if "abajo" in self.sectores_objetivo and abs(pose.yaw) <= 18.0 and -30.0 <= pose.pitch <= -5.0:
            return "abajo"
        if abs(pose.yaw) <= 15.0 and (
            -8.0 <= pose.pitch <= 10.0 or "arriba" not in self.sectores_objetivo
        ):
            return "frente"
        return None

    def _progreso(self) -> float:
        total_req = len(self.sectores_objetivo) * self.frames_por_sector
        if total_req <= 0:
            return 1.0
        return min(1.0, sum(self.conteos.values()) / float(total_req))

    def _mensaje_pendientes(self, pendientes: list[str]) -> str:
        if not pendientes:
            return "Barrido 3D completado."
        if len(pendientes) == 1:
            clave = pendientes[0]
            return f"Solo falta: {ETIQUETAS_SECTOR_FALTA.get(clave, clave)}"
        etiquetas = ", ".join(ETIQUETAS_SECTOR_CORTO.get(s, s.upper()) for s in pendientes)
        return f"Faltan: {etiquetas}"

    def actualizar(
        self,
        pose: PoseCabeza | None,
        *,
        calidad_ok: bool = True,
        motivo_calidad: str = "",
        nitidez: float = 0.0,
        res_3d: Any | None = None,
    ) -> ResultadoBarridoLibre:
        pendientes = [s for s in self.sectores_objetivo if s not in self.hechas]
        if not pendientes:
            verif_ok = evaluar_verificacion_3d_enrolamiento(res_3d, sector="frente")
            return ResultadoBarridoLibre(
                hechas=list(self.hechas),
                pendientes=[],
                sectores_objetivo=list(self.sectores_objetivo),
                sector_activo=None,
                sector_captura=None,
                capturar=False,
                sector_recien_completado=False,
                completado=True,
                coincide=True,
                progreso_total=1.0,
                instruccion="Barrido completado",
                mensaje="Enrolamiento 3D completado.",
                verificacion_3d=verif_ok,
            )

        sector = self.clasificar_sector(pose) if pose is not None else None
        verif = evaluar_verificacion_3d_enrolamiento(res_3d, sector=sector)
        instruccion_base = (
            "Solo falta: " + ETIQUETAS_SECTOR_FALTA.get(pendientes[0], pendientes[0])
            if len(pendientes) == 1
            else "Mové la cabeza en círculo suave"
        )

        if pose is None:
            msg = verif.mensaje if (verif.tiene_profundidad and not verif.ok) else "Ubique su rostro frente a la cámara."
            return ResultadoBarridoLibre(
                hechas=list(self.hechas),
                pendientes=pendientes,
                sectores_objetivo=list(self.sectores_objetivo),
                sector_activo=None,
                sector_captura=None,
                capturar=False,
                sector_recien_completado=False,
                completado=False,
                coincide=False,
                progreso_total=self._progreso(),
                instruccion=instruccion_base,
                mensaje=msg,
                verificacion_3d=verif,
            )

        if not verif.ok:
            return ResultadoBarridoLibre(
                hechas=list(self.hechas),
                pendientes=pendientes,
                sectores_objetivo=list(self.sectores_objetivo),
                sector_activo=sector,
                sector_captura=None,
                capturar=False,
                sector_recien_completado=False,
                completado=False,
                coincide=False,
                progreso_total=self._progreso(),
                instruccion=instruccion_base,
                mensaje=verif.mensaje,
                verificacion_3d=verif,
            )

        if not calidad_ok:
            return ResultadoBarridoLibre(
                hechas=list(self.hechas),
                pendientes=pendientes,
                sectores_objetivo=list(self.sectores_objetivo),
                sector_activo=sector,
                sector_captura=None,
                capturar=False,
                sector_recien_completado=False,
                completado=False,
                coincide=False,
                progreso_total=self._progreso(),
                instruccion=instruccion_base,
                mensaje=motivo_calidad or "Ajuste iluminación o enfoque.",
                verificacion_3d=verif,
            )

        if sector is None or sector not in self.sectores_objetivo:
            msg_giro = (
                "Gire un poco menos para mantener ojos visibles."
                if abs(pose.yaw) > 52.0
                else self._mensaje_pendientes(pendientes)
            )
            return ResultadoBarridoLibre(
                hechas=list(self.hechas),
                pendientes=pendientes,
                sectores_objetivo=list(self.sectores_objetivo),
                sector_activo=None,
                sector_captura=None,
                capturar=False,
                sector_recien_completado=False,
                completado=False,
                coincide=False,
                progreso_total=self._progreso(),
                instruccion=instruccion_base,
                mensaje=msg_giro,
                verificacion_3d=verif,
            )

        self.conteos[sector] = min(self.frames_por_sector, self.conteos[sector] + 1)
        capturar = False
        sector_captura: str | None = None
        if self.mejor_calidad[sector] < 0.0 or float(nitidez) > self.mejor_calidad[sector]:
            self.mejor_calidad[sector] = float(nitidez)
            capturar = True
            sector_captura = sector

        recien_completado = False
        if self.conteos[sector] >= self.frames_por_sector and sector not in self.hechas:
            self.hechas.append(sector)
            recien_completado = True

        pendientes_post = [s for s in self.sectores_objetivo if s not in self.hechas]
        completado = len(pendientes_post) == 0
        progreso = 1.0 if completado else self._progreso()
        instruccion_post = (
            "Barrido completado"
            if completado
            else (
                "Solo falta: " + ETIQUETAS_SECTOR_FALTA.get(pendientes_post[0], pendientes_post[0])
                if len(pendientes_post) == 1
                else "Mové la cabeza en círculo suave"
            )
        )
        mensaje_post = self._mensaje_pendientes(pendientes_post)
        if verif.tiene_profundidad and not completado:
            mensaje_post = f"{verif.mensaje} | {mensaje_post}"

        return ResultadoBarridoLibre(
            hechas=list(self.hechas),
            pendientes=pendientes_post,
            sectores_objetivo=list(self.sectores_objetivo),
            sector_activo=sector,
            sector_captura=sector_captura,
            capturar=capturar,
            sector_recien_completado=recien_completado,
            completado=completado,
            coincide=True,
            progreso_total=progreso,
            instruccion=instruccion_post,
            mensaje=mensaje_post,
            verificacion_3d=verif,
        )
