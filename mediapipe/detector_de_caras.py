from __future__ import annotations
import logging
import sys
import time
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11 (ej. Linux Mint 21 / Python 3.10)
    import tomli as tomllib  # type: ignore[import-not-found,no-redef]
from pathlib import Path
from typing import Any

import cv2 as cv
import mediapipe as mp
import numpy as np

PROYECTO_DIR = Path(__file__).resolve().parent.parent
MEDIAPIPE_DIR = Path(__file__).resolve().parent
if str(PROYECTO_DIR) not in sys.path:
    sys.path.insert(0, str(PROYECTO_DIR))

from hardware.camara import (
    LectorVideoSeguro,
    guardar_frame_disco_seguro,
    guardar_frame_jpeg,
    normalizar_origen_camara,
    obtener_frame_subido_jpeg,
)
from hardware.serie import ClienteFichadorSerie
from nucleo.adaptacion import BufferPistaTopK, DetectorAlertaEntorno
from nucleo.base_datos import RepositorioLIS
from nucleo.comparacion import IndiceEmbeddingsRAM, consultar_embeddings
from nucleo.eventos import crear_evento, derivar_estado
from nucleo.alineacion import (
    alinear_rostro_5p,
    extraer_5_puntos_landmarker,
    extraer_puntos_blazeface,
)
from nucleo.iluminacion import evaluar_calidad
from nucleo.kinect import (
    CAPAS_KINECT_VALIDAS,
    AdaptadorKinectOpenCV,
    ResultadoAntiSpoof3D,
    aplicar_capa_kinect,
    evaluar_antispoof_3d,
)
from nucleo.pose import EstimadorPose, GuiaBarridoLibre3D, GuiaDePoses, PoseCabeza, pasos_para
from nucleo.reconocimiento import (
    RESOLUCIONES_SOPORTADAS,
    nombre_modelo_resolucion,
    obtener_extractor,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def cargar_configuracion() -> dict[str, Any]:
    ruta_cfg = PROYECTO_DIR / "config.toml"
    if ruta_cfg.exists():
        with open(ruta_cfg, "rb") as f:
            return tomllib.load(f)
    return {}


def _ascii_seguro(texto: str) -> str:
    """Convierte acentos a ASCII básico para renderizado seguro en fuentes Hershey de OpenCV."""
    reemplazos = {
        "á": "a", "é": "e", "í": "i", "ó": "o", "ú": "u",
        "Á": "A", "É": "E", "Í": "I", "Ó": "O", "Ú": "U",
        "ñ": "n", "Ñ": "N", "ü": "u", "Ü": "U", "…": "...",
    }
    res = str(texto or "")
    for orig, dest in reemplazos.items():
        res = res.replace(orig, dest)
    return "".join(c for c in res if ord(c) < 128)


class PistaRostro:
    def __init__(self, bbox: tuple[int, int, int, int], centro: tuple[int, int]) -> None:
        self.bbox = bbox
        self.centro = centro
        self.frames_estables = 1
        self.frames_desde_inferencia = 999
        self.reconocido = False
        self.nombre = "Estabilizando..."
        self.distancia = 9.99
        self.distancia_segundo: float | None = None
        self.margen: float | None = None
        self.candidato_mas_cercano: str | None = None
        self.segundo_candidato: str | None = None
        self.ultima_nitidez: float = 0.0
        self.ultimo_brillo: float = 0.0
        self.ultimo_embedding: np.ndarray | None = None
        self.buffer_top3 = BufferPistaTopK(capacidad=3)
        self.gesto_actual: str | None = None
        self.frames_gesto = 0
        self.antispoof_3d: ResultadoAntiSpoof3D | None = None
        self.ultima_det_mp: Any = None


class PipelineReconocimientoLIS:
    def __init__(self, fuente_camara: int | str | None = None, mostrar_ventana: bool = True) -> None:
        self.config = cargar_configuracion()
        params = self.config.get("parametros", {})
        modelos_cfg = self.config.get("modelos", {})
        cam_cfg = self.config.get("camara", {})

        self.umbral: float = float(params.get("umbral_reconocimiento", 0.68))
        self.metodo_comp: str = str(params.get("metodo_comparacion", "minimo"))
        self.margen_separacion: float = float(params.get("margen_separacion", 0.04))
        self.pad_crop_cara: float = float(params.get("pad_crop_cara", 0.06))
        res_cfg = int(params.get("resolucion_recorte", 160))
        self.resolucion_recorte: int = res_cfg if res_cfg in RESOLUCIONES_SOPORTADAS else 160
        self.frames_estable_req: int = int(params.get("frames_cara_estable", 3))
        self.tolerancia_px: int = int(params.get("tolerancia_movimiento_px", 45))
        self.frames_gesto_req: int = int(params.get("frames_confirmacion_gesto", 5))
        self.cooldown_seg: float = float(params.get("cooldown_gesto_segundos", 4.0))
        self.sostener_pose_seg: float = float(params.get("sostener_pose_segundos", 0.5))
        self.proyecto: str = str(params.get("proyecto", "LIS"))
        self.tiempo_standby_cfg: float = float(params.get("tiempo_standby_segundos", 25.0))

        self.mostrar_ventana = mostrar_ventana and bool(cam_cfg.get("mostrar_ventana_local", True))
        self.espejo = bool(cam_cfg.get("espejo", True))

        url_stream = str(cam_cfg.get("url_stream", "")).strip()
        self.fuente_camara = fuente_camara if fuente_camara is not None else (url_stream or int(cam_cfg.get("indice", 0)))
        self.capa_kinect: str = "puntos"
        self.ultimo_depth_mm: np.ndarray | None = None

        self.repositorio = RepositorioLIS()
        if fuente_camara is None:
            orden_prev = self.repositorio.leer_estado_runtime("orden_camara", {})
            fuente_prev = str(orden_prev.get("fuente", "")).strip()
            if fuente_prev and fuente_prev.lower() != "navegador":
                self.fuente_camara = fuente_prev
            capa_prev = str(orden_prev.get("capa_kinect", "")).strip().lower()
            if capa_prev in CAPAS_KINECT_VALIDAS:
                self.capa_kinect = capa_prev
        self.fichador = ClienteFichadorSerie(repositorio=self.repositorio)
        self.fichador.registrar_callback_boton(self._on_boton_hardware)

        self.motor_embeddings: str = str(modelos_cfg.get("motor_embeddings", "edgeface_s")).strip().lower()
        ruta_onnx_cfg = str(modelos_cfg.get("ruta_modelo_onnx", "modelos_onnx/edgeface_s_gamma_05.onnx")).strip()
        ruta_onnx = Path(ruta_onnx_cfg)
        if not ruta_onnx.is_absolute():
            ruta_onnx = PROYECTO_DIR / ruta_onnx
        self.usar_alineacion_5p: bool = bool(modelos_cfg.get("usar_alineacion_5p", True))
        self.usar_flip_tta: bool = bool(modelos_cfg.get("usar_flip_tta", True))

        self.extractor = obtener_extractor(
            tipo_motor=self.motor_embeddings,
            ruta_modelo_onnx=ruta_onnx,
            resolucion=self.resolucion_recorte,
        )
        self.modelo_activo: str = self.extractor.nombre_modelo
        self.es_modelo_onnx: bool = not (
            self.modelo_activo == "vggface2" or self.modelo_activo.startswith("vggface2_")
        )
        if self.es_modelo_onnx:
            self.resolucion_recorte = 112

        # Estado de reposo / Standby inteligente
        self.standby = True
        self.tiempo_expiracion_standby: float = 0.0

        # Diccionario Hot-Swap + Índices vectorizados con recarga atómica
        self.galerias_por_resolucion: dict[int, dict[str, list[np.ndarray]]] = {}
        self.indices_por_resolucion: dict[int, IndiceEmbeddingsRAM] = {}
        self.detector_alerta_entorno = DetectorAlertaEntorno()
        self._recargar_galerias()
        self.repositorio.guardar_estado_runtime(
            "config_reconocimiento",
            {
                "motor": self.motor_embeddings,
                "modelo": self.modelo_activo,
                "resolucion": self.resolucion_recorte,
                "resoluciones_disponibles": [112] if self.es_modelo_onnx else list(RESOLUCIONES_SOPORTADAS),
                "alineacion_5p": self.usar_alineacion_5p,
                "flip_tta": self.usar_flip_tta,
                "umbral": self.umbral,
            },
        )

        self.ultimo_disparo_por_persona: dict[str, float] = {}
        self.banner_feedback: tuple[str, tuple[int, int, int], float] | None = None

        self.ruta_modelo_caras = MEDIAPIPE_DIR / modelos_cfg.get("detector_caras", "blaze_face_short_range.tflite")
        self.ruta_modelo_manos = MEDIAPIPE_DIR / modelos_cfg.get("reconocedor_manos", "manos/gesture_recognizer.task")
        self.ruta_frame_compartido = PROYECTO_DIR / "datos" / "ultimo_frame.jpg"
        self.ruta_frame_compartido.parent.mkdir(parents=True, exist_ok=True)

        self.ultimas_caras_mp: Any = None
        self.ultimas_manos_mp: Any = None
        self.pistas: list[PistaRostro] = []

        # Buffers multi-resolución para el alta: {112: [emb1, ...], 128: [...], 160: [...], 224: [...]}
        self.buffers_alta_multires: dict[int, list[np.ndarray]] = {r: [] for r in RESOLUCIONES_SOPORTADAS}
        self.mejores_embs_sector: dict[str, dict[int, np.ndarray]] = {}
        self.nombre_enrolando: str | None = None
        self.ultimo_frame_captura_alta: int = 0
        self._foto_verificacion_alta: bytes | None = None

        # Alta guiada por poses
        self.ruta_landmarks = MEDIAPIPE_DIR / modelos_cfg.get("landmarks_caras", "face_landmarker.task")
        self._landmarker: Any = None
        self.estimador_pose = EstimadorPose(espejo=self.espejo)
        self.guia: GuiaDePoses | None = None
        self.hud_guia: dict[str, Any] | None = None

    def _recargar_galerias(self) -> None:
        """Carga en RAM los bancos e índices del modelo activo con swap atómico."""
        if self.es_modelo_onnx:
            gal = self.repositorio.cargar_diccionario_embeddings(
                modelo=self.modelo_activo, con_fallback=False
            )
            self.galerias_por_resolucion = {112: gal}
            self.indices_por_resolucion = {112: IndiceEmbeddingsRAM(gal)}
            return

        nuevas_galerias: dict[int, dict[str, list[np.ndarray]]] = {}
        nuevos_indices: dict[int, IndiceEmbeddingsRAM] = {}
        for r in RESOLUCIONES_SOPORTADAS:
            clave_mod = nombre_modelo_resolucion(r)
            # con_fallback=True permite que perfiles antiguos (solo en 160) sigan funcionando
            gal = self.repositorio.cargar_diccionario_embeddings(modelo=clave_mod, con_fallback=True)
            nuevas_galerias[r] = gal
            nuevos_indices[r] = IndiceEmbeddingsRAM(gal)
        self.galerias_por_resolucion = nuevas_galerias
        self.indices_por_resolucion = nuevos_indices

    @property
    def base_embeddings_activa(self) -> dict[str, list[np.ndarray]]:
        return self.galerias_por_resolucion.get(self.resolucion_recorte, {})

    @property
    def indice_activo(self) -> IndiceEmbeddingsRAM:
        idx = self.indices_por_resolucion.get(self.resolucion_recorte)
        if idx is None:
            idx = IndiceEmbeddingsRAM(self.base_embeddings_activa)
            self.indices_por_resolucion[self.resolucion_recorte] = idx
        return idx

    def _sincronizar_config_reconocimiento(self) -> None:
        """Verifica si desde la interfaz web se solicitó un Hot-Swap de resolución."""
        if self.es_modelo_onnx:
            return
        cfg = self.repositorio.leer_estado_runtime("config_reconocimiento", {})
        if not cfg:
            return
        res_solicitada = int(cfg.get("resolucion", self.resolucion_recorte))
        if res_solicitada in RESOLUCIONES_SOPORTADAS and res_solicitada != self.resolucion_recorte:
            self.resolucion_recorte = res_solicitada
            self.extractor.fijar_resolucion(res_solicitada)
            # Forzar re-inferencia inmediata de todos los rostros en cámara con la nueva resolución
            for p in self.pistas:
                p.frames_desde_inferencia = 999
            self.banner_feedback = (
                f"HOT-SWAP ACTIVO: Resolucion cambiada a {res_solicitada}x{res_solicitada}px",
                (15, 110, 210),
                time.time() + 3.0,
            )
            logging.info("Hot-Swap de resolución aplicado: %dx%d px", res_solicitada, res_solicitada)

    def _cb_caras(self, result: Any, output_image: Any, timestamp_ms: int) -> None:
        self.ultimas_caras_mp = result

    def _cb_manos(self, result: Any, output_image: Any, timestamp_ms: int) -> None:
        self.ultimas_manos_mp = result

    def _abrir_camara(self) -> Any:
        fuente_norm = normalizar_origen_camara(self.fuente_camara)
        if fuente_norm in ("kinect_rgb", "kinect_ir"):
            modo_k = "ir" if fuente_norm == "kinect_ir" else "rgb"
            logging.info("Abriendo Microsoft Kinect v1 en modo %s", modo_k.upper())
            try:
                return AdaptadorKinectOpenCV(modo=modo_k)
            except Exception as exc:
                logging.warning("No se pudo abrir Kinect (%s): %s", modo_k, exc)
                return cv.VideoCapture()
        if isinstance(fuente_norm, str) and not fuente_norm.isdigit():
            if fuente_norm.lower() in ("simulada", "simulado", "virtual", "mock"):
                logging.info("Iniciando en modo cámara simulada (sin hardware).")
                return cv.VideoCapture()
            logging.info("Abriendo stream de cámara en %s", fuente_norm)
            try:
                cap = cv.VideoCapture(fuente_norm)
                return LectorVideoSeguro(cap) if cap.isOpened() else cap
            except Exception as exc:
                logging.warning("Excepción al conectar con stream %s: %s", fuente_norm, exc)
                return cv.VideoCapture()
        try:
            idx = int(fuente_norm)
            backend = str(self.config.get("camara", {}).get("backend", "auto")).lower()
            if backend == "dshow" and sys.platform.startswith("win"):
                cap = cv.VideoCapture(idx, cv.CAP_DSHOW)
            elif backend == "v4l2" and sys.platform.startswith("linux"):
                cap = cv.VideoCapture(idx, cv.CAP_V4L2)
            else:
                cap = cv.VideoCapture(idx)
            if not cap.isOpened():
                cap = cv.VideoCapture(idx)
            return LectorVideoSeguro(cap) if cap.isOpened() else cap
        except Exception as exc:
            logging.warning("Excepción al abrir cámara %s: %s.", self.fuente_camara, exc)
            return cv.VideoCapture()

    def _obtener_landmarker(self) -> Any:
        if self._landmarker is not None:
            return self._landmarker
        if not self.ruta_landmarks.exists():
            logging.warning("No se encontró el modelo FaceLandmarker en %s", self.ruta_landmarks)
            self._landmarker = False
            return False
        try:
            BaseOptions = mp.tasks.BaseOptions
            FaceLandmarker = mp.tasks.vision.FaceLandmarker
            FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
            VisionRunningMode = mp.tasks.vision.RunningMode

            opts = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(self.ruta_landmarks)),
                running_mode=VisionRunningMode.IMAGE,
                num_faces=1,
            )
            self._landmarker = FaceLandmarker.create_from_options(opts)
            return self._landmarker
        except Exception:
            logging.exception("Fallo al inicializar FaceLandmarker")
            self._landmarker = False
            return False

    def _publicar_estado_camara(self, fps_actual: float) -> None:
        """Publica el estado vivo de cámara/Kinect para el tablero web incluso en Stand-by."""
        self.repositorio.guardar_estado_runtime(
            "camara_estado",
            {
                "activa": True,
                "standby": self.standby,
                "fps": round(fps_actual, 1),
                "rostros_en_cuadro": len(self.pistas),
                "fuente": str(self.fuente_camara),
                "resolucion": self.resolucion_recorte,
                "capa_kinect": self.capa_kinect,
                "kinect_depth_activo": self.ultimo_depth_mm is not None,
            },
        )

    def _cerrar_landmarker(self) -> None:
        if self._landmarker and hasattr(self._landmarker, "close"):
            try:
                self._landmarker.close()
            except Exception:
                pass
        self._landmarker = None

    def _preparar_recorte_para_extractor(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        *,
        det_blazeface: Any = None,
        landmarks_mp: Any = None,
    ) -> np.ndarray | None:
        """Obtiene el recorte alineado 5p/3p (si está activo) o el recorte rectangular."""
        fh, fw = frame_bgr.shape[:2]
        if self.usar_alineacion_5p:
            puntos = None
            if landmarks_mp is not None:
                puntos = extraer_5_puntos_landmarker(landmarks_mp, fw, fh)
            if puntos is None and det_blazeface is not None:
                puntos = extraer_puntos_blazeface(det_blazeface, fw, fh)
            if puntos is not None:
                alineado = alinear_rostro_5p(
                    frame_bgr, puntos, tamano_salida=self.resolucion_recorte
                )
                if alineado is not None:
                    return alineado

        x, y, w, h = bbox
        pad_x, pad_y = int(w * self.pad_crop_cara), int(h * self.pad_crop_cara)
        x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
        x2, y2 = min(fw, x + w + pad_x), min(fh, y + h + pad_y)
        recorte = frame_bgr[y1:y2, x1:x2]
        return recorte if recorte.size > 0 else None

    def _actualizar_pistas(
        self,
        frame_bgr: np.ndarray,
        cajas_detectadas: list[tuple[int, int, int, int]],
        detecciones_mp: list[Any] | None = None,
    ) -> list[PistaRostro]:
        nuevas_pistas: list[PistaRostro] = []
        cajas_asignadas = set()

        for pista in self.pistas:
            mejor_idx = -1
            menor_dist = 999999.0
            cx, cy = pista.centro
            for idx_caja, caja in enumerate(cajas_detectadas):
                if idx_caja in cajas_asignadas:
                    continue
                x, y, w, h = caja
                c_caja = (x + w // 2, y + h // 2)
                dist = ((cx - c_caja[0]) ** 2 + (cy - c_caja[1]) ** 2) ** 0.5
                if dist < menor_dist and dist <= self.tolerancia_px:
                    menor_dist = dist
                    mejor_idx = idx_caja

            if mejor_idx != -1:
                cajas_asignadas.add(mejor_idx)
                x, y, w, h = cajas_detectadas[mejor_idx]
                cx, cy = x + w // 2, y + h // 2
                pista.bbox = (x, y, w, h)
                pista.centro = (cx, cy)
                pista.frames_estables += 1
                pista.frames_desde_inferencia += 1
                if detecciones_mp is not None and mejor_idx < len(detecciones_mp):
                    pista.ultima_det_mp = detecciones_mp[mejor_idx]
                nuevas_pistas.append(pista)

        for idx_caja, caja in enumerate(cajas_detectadas):
            if idx_caja not in cajas_asignadas:
                x, y, w, h = caja
                nueva = PistaRostro((x, y, w, h), (x + w // 2, y + h // 2))
                if detecciones_mp is not None and idx_caja < len(detecciones_mp):
                    nueva.ultima_det_mp = detecciones_mp[idx_caja]
                nuevas_pistas.append(nueva)

        for pista in nuevas_pistas:
            x, y, w, h = pista.bbox
            debe_inferir = (
                pista.frames_estables == self.frames_estable_req
                or (pista.frames_estables > self.frames_estable_req and pista.frames_desde_inferencia >= 15)
                or (self.nombre_enrolando is not None and pista.frames_estables >= 2)
            )

            if debe_inferir:
                fh, fw = frame_bgr.shape[:2]
                pad_x, pad_y = int(w * self.pad_crop_cara), int(h * self.pad_crop_cara)
                x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
                x2, y2 = min(fw, x + w + pad_x), min(fh, y + h + pad_y)
                recorte = frame_bgr[y1:y2, x1:x2]

                if recorte is not None and recorte.size > 0:
                    cal = evaluar_calidad(recorte)
                    recorte_modelo = self._preparar_recorte_para_extractor(
                        frame_bgr,
                        pista.bbox,
                        det_blazeface=pista.ultima_det_mp,
                    )
                    if recorte_modelo is None:
                        recorte_modelo = recorte
                    emb = self.extractor.generar_embedding(
                        recorte_modelo,
                        resolucion=self.resolucion_recorte,
                        usar_flip_tta=self.usar_flip_tta,
                    )
                    if emb is not None:
                        pista.buffer_top3.registrar(
                            emb,
                            nitidez=float(cal["nitidez"]),
                            brillo=float(cal["brillo"]),
                            calidad_ok=bool(cal["ok"]),
                        )
                        emb_consulta = pista.buffer_top3.embedding_fusionado()
                        if emb_consulta is None:
                            emb_consulta = emb
                        pista.ultimo_embedding = emb_consulta
                        pista.ultima_nitidez = float(cal["nitidez"])
                        pista.ultimo_brillo = float(cal["brillo"])
                        pista.frames_desde_inferencia = 0
                        res = self.indice_activo.consultar(
                            emb_consulta,
                            umbral=self.umbral,
                            metodo=self.metodo_comp,
                            margen_separacion=self.margen_separacion,
                        )
                        era_reconocido = pista.reconocido
                        pista.reconocido = res["reconocido"]
                        pista.nombre = res["nombre"]
                        pista.distancia = res["distancia"]
                        pista.distancia_segundo = res.get("distancia_segundo")
                        pista.margen = res.get("margen")
                        pista.candidato_mas_cercano = res.get("candidato_mas_cercano")
                        pista.segundo_candidato = res.get("segundo_candidato")
                        if not pista.reconocido and pista.frames_estables == self.frames_estable_req:
                            clave_f = pista.candidato_mas_cercano or "desconocido"
                            if pista.candidato_mas_cercano and self.detector_alerta_entorno.registrar_fallo(clave_f):
                                logging.warning(
                                    "Alerta ambiental: múltiples usuarios distintos fallando en ventana reciente."
                                )
                        if pista.reconocido and not era_reconocido and self.nombre_enrolando is None:
                            ult_ev = self.ultimo_disparo_por_persona.get(pista.nombre, 0.0)
                            if time.time() - ult_ev > 3.5:
                                self.fichador.cambiar_rgb(0, 180, 215)
                                self.fichador.cambiar_rgb(255, 170, 0)  # Ámbar / Amarillo
                                self.fichador.mostrar_mensaje(f"HOLA {pista.nombre[:11].upper()}", "PALMA:IN PULG:OUT")

        self.pistas = nuevas_pistas
        return self.pistas

    def _despertar_sistema(self, segundos: float | None = None) -> None:
        """Despierta el pipeline del modo Stand-by activando el reconocimiento facial y gestos."""
        duracion = segundos or self.tiempo_standby_cfg
        estaba_en_standby = self.standby
        self.standby = False
        self.tiempo_expiracion_standby = time.time() + duracion
        self.repositorio.guardar_estado_runtime("touch_wake", {"activo": False, "t": time.time()})
        if estaba_en_standby:
            self.ultimas_manos_mp = None
            self.ultimas_caras_mp = None
            self.pistas = []
            self.fichador.cambiar_rgb(0, 180, 240)  # Celeste activo
            self.fichador.mostrar_mensaje("CAMARA ACTIVA", "HAGA SU GESTO")
            self.fichador.sonar_beep("wake")
            self.banner_feedback = (f"Camara activa ({int(duracion)}s): Muestre palma o pulgar", (0, 200, 255), time.time() + 3.0)
            logging.info("Sistema despertado por sensor Touch. Ventana activa: %.1f s", duracion)

    def _entrar_en_standby(self) -> None:
        """Pone el sistema en modo reposo de bajo consumo."""
        self.standby = True
        self.tiempo_expiracion_standby = 0.0
        self.pistas = []
        self.ultimas_manos_mp = None
        self.ultimas_caras_mp = None
        self.banner_feedback = None
        self.fichador.resetear()
        self.repositorio.guardar_estado_runtime("touch_wake", {"activo": False, "t": time.time()})
        logging.info("Sistema en modo Stand-by (reposo). Esperando toque en sensor.")

    def _on_boton_hardware(self, accion: str) -> None:
        """Maneja eventos físicos enviados por el Arduino (TOUCH en D2)."""
        if accion == "TOUCH":
            self._despertar_sistema()

    def _limpiar_buffers_alta(self) -> None:
        for r in RESOLUCIONES_SOPORTADAS:
            self.buffers_alta_multires[r].clear()
        self.mejores_embs_sector.clear()
        self._foto_verificacion_alta = None

    def _capturar_miniatura_alta(self, recorte_bgr: np.ndarray, es_frontal: bool = False) -> None:
        """Retiene en RAM una miniatura JPEG <= 240 px solo por si el alta queda pendiente de revisión."""
        if recorte_bgr is None or recorte_bgr.size == 0:
            return
        if self._foto_verificacion_alta is not None and not es_frontal:
            return
        try:
            h, w = recorte_bgr.shape[:2]
            if w > 240:
                escala = 240.0 / float(w)
                mini = cv.resize(recorte_bgr, (240, max(1, int(h * escala))), interpolation=cv.INTER_AREA)
            else:
                mini = recorte_bgr
            ok_jpg, buf = cv.imencode(".jpg", mini, [int(cv.IMWRITE_JPEG_QUALITY), 75])
            if ok_jpg:
                self._foto_verificacion_alta = buf.tobytes()
        except Exception:
            pass

    def _extraer_embs_alta(
        self,
        frame_bgr: np.ndarray,
        recorte_bgr: np.ndarray,
        pista: PistaRostro,
        landmarks: Any = None,
        *,
        es_frontal: bool = False,
    ) -> tuple[dict[int, np.ndarray], np.ndarray | None]:
        """Calcula los embeddings de enrolamiento (EdgeFace-S 5p+TTA o FaceNet multires)."""
        self._capturar_miniatura_alta(recorte_bgr, es_frontal=es_frontal)
        recorte_modelo = self._preparar_recorte_para_extractor(
            frame_bgr,
            pista.bbox,
            det_blazeface=pista.ultima_det_mp,
            landmarks_mp=landmarks,
        )
        if recorte_modelo is None:
            recorte_modelo = recorte_bgr

        if self.es_modelo_onnx:
            emb_ref = self.extractor.generar_embedding(
                recorte_modelo, usar_flip_tta=self.usar_flip_tta
            )
            embs_multi = {112: emb_ref} if emb_ref is not None else {}
        else:
            embs_multi = self.extractor.generar_embeddings_multiresolucion(recorte_bgr)
            emb_ref = embs_multi.get(160)
        return embs_multi, emb_ref

    def _abortar_alta_duplicada(
        self,
        nombre_objetivo: str,
        emb_ref: np.ndarray,
        clave_res_alta: int,
        *,
        muestras_totales: int | None = None,
    ) -> bool:
        """Verifica duplicados contra otros perfiles; si coincide, cancela y devuelve True."""
        otras_caras = {
            k: v
            for k, v in self.galerias_por_resolucion.get(clave_res_alta, {}).items()
            if k.lower() != nombre_objetivo.lower()
        }
        chequeo = consultar_embeddings(emb_ref, otras_caras, self.umbral, self.metodo_comp)
        if not chequeo["reconocido"]:
            return False

        duplicado_de = chequeo["nombre"]
        msg_err = f"Rostro ya registrado bajo '{duplicado_de}' (d={chequeo['distancia']:.2f})."
        logging.warning(msg_err)
        payload: dict[str, Any] = {
            "activo": False,
            "nombre": nombre_objetivo,
            "estado": "error_duplicado",
            "mensaje": msg_err,
        }
        if muestras_totales is not None:
            payload["muestras_totales"] = muestras_totales
            payload["muestras_capturadas"] = 0
        self.repositorio.guardar_estado_runtime("orden_enrolamiento", payload)
        self.banner_feedback = (msg_err, (0, 0, 230), time.time() + 4.0)
        self.fichador.notificar_evento_acceso("DUPLICADO", "error")
        self.nombre_enrolando = None
        self._limpiar_buffers_alta()
        self.guia = None
        self.hud_guia = None
        self._cerrar_landmarker()
        return True

    def _persistir_alta_multiresolucion(self, nombre_objetivo: str) -> int:
        """Guarda las muestras capturadas en SQLite para el modelo activo y recarga galerías."""
        if self.es_modelo_onnx:
            vectores = self.buffers_alta_multires.get(112, [])
            if vectores:
                self.repositorio.guardar_embeddings_persona(
                    nombre=nombre_objetivo,
                    embeddings=vectores,
                    modelo=self.modelo_activo,
                    reemplazar=True,
                    sincronizar_csv=False,
                )
            self._recargar_galerias()
            for p in self.pistas:
                p.frames_desde_inferencia = 999
            self._persistir_foto_alta_pendiente(nombre_objetivo)
            return len(vectores)

        total_muestras = len(self.buffers_alta_multires.get(160, []))
        for r in RESOLUCIONES_SOPORTADAS:
            vectores_r = self.buffers_alta_multires.get(r, [])
            if vectores_r:
                self.repositorio.guardar_embeddings_persona(
                    nombre=nombre_objetivo,
                    embeddings=vectores_r,
                    modelo=nombre_modelo_resolucion(r),
                    reemplazar=True,
                    sincronizar_csv=(r == 160),
                )
        self._recargar_galerias()
        # Forzar re-evaluación inmediata en el próximo frame
        for p in self.pistas:
            p.frames_desde_inferencia = 999
        self._persistir_foto_alta_pendiente(nombre_objetivo)
        return total_muestras

    def _persistir_foto_alta_pendiente(self, nombre_objetivo: str) -> None:
        """Solo guarda miniatura temporal en disco si el perfil quedó pendiente de aprobación."""
        foto = self._foto_verificacion_alta
        self._foto_verificacion_alta = None
        if not foto:
            return
        try:
            perfil = self.repositorio.obtener_persona(nombre_objetivo, modelo=self.modelo_activo)
            if perfil and perfil.get("estado_alta") == "pendiente":
                self.repositorio.registrar_foto_pendiente(perfil["id"], foto, dias_ttl=14)
        except Exception:
            logging.debug("No se pudo guardar foto temporal de alta pendiente", exc_info=True)

    def _procesar_enrolamiento_activo(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        depth_mm: np.ndarray | None = None,
    ) -> None:
        orden = self.repositorio.leer_estado_runtime("orden_enrolamiento", {"activo": False})
        if not orden.get("activo"):
            if self.nombre_enrolando is not None:
                self.nombre_enrolando = None
                self._limpiar_buffers_alta()
                self.guia = None
                self.hud_guia = None
                self._cerrar_landmarker()
            return

        nombre_objetivo = str(orden.get("nombre", "")).strip()
        es_guiado = bool(orden.get("guiado", False))
        muestras_totales = int(orden.get("muestras_totales", 5))
        modo_guiado = str(orden.get("modo", "libre_3d")).strip().lower()

        if self.nombre_enrolando != nombre_objetivo:
            self.nombre_enrolando = nombre_objetivo
            self._limpiar_buffers_alta()
            self._recargar_galerias()
            if es_guiado:
                if modo_guiado == "estricto":
                    self.guia = GuiaDePoses(pasos=pasos_para(muestras_totales), sostener_seg=self.sostener_pose_seg)
                else:
                    self.guia = GuiaBarridoLibre3D(cantidad=muestras_totales, frames_por_sector=3)
                self.estimador_pose.reiniciar()

        if not self.pistas:
            orden["mensaje"] = f"Buscando rostro de {nombre_objetivo} en cámara..."
            self.hud_guia = None
            self.repositorio.guardar_estado_runtime("orden_enrolamiento", orden)
            return

        pista_principal = max(self.pistas, key=lambda p: p.bbox[2] * p.bbox[3])
        x, y, w, h = pista_principal.bbox
        fh, fw = frame_bgr.shape[:2]
        pad_x, pad_y = int(w * self.pad_crop_cara), int(h * self.pad_crop_cara)
        x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
        x2, y2 = min(fw, x + w + pad_x), min(fh, y + h + pad_y)
        recorte_bgr = frame_bgr[y1:y2, x1:x2]

        if recorte_bgr is None or recorte_bgr.size == 0:
            return

        calidad = evaluar_calidad(recorte_bgr)
        clave_res_alta = 112 if self.es_modelo_onnx else 160
        muestras_actuales = len(self.buffers_alta_multires[clave_res_alta])

        if es_guiado:
            landmarker = self._obtener_landmarker()
            pose: PoseCabeza | None = None
            landmarks = None
            if landmarker:
                try:
                    rgb_frame = cv.cvtColor(frame_bgr, cv.COLOR_BGR2RGB)
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    res_lm = landmarker.detect(mp_img)
                    if res_lm and res_lm.face_landmarks:
                        landmarks = res_lm.face_landmarks[0]
                        pose = self.estimador_pose.estimar(landmarks)
                except Exception:
                    pass

            if self.guia is None:
                if modo_guiado == "estricto":
                    self.guia = GuiaDePoses(pasos=pasos_para(muestras_totales), sostener_seg=self.sostener_pose_seg)
                else:
                    self.guia = GuiaBarridoLibre3D(cantidad=muestras_totales, frames_por_sector=3)

            if isinstance(self.guia, GuiaBarridoLibre3D):
                res_3d = (
                    evaluar_antispoof_3d(depth_mm, pista_principal.bbox)
                    if depth_mm is not None
                    else None
                )
                res_libre = self.guia.actualizar(
                    pose,
                    calidad_ok=bool(calidad["ok"]),
                    motivo_calidad=str(calidad["motivo"]),
                    nitidez=float(calidad["nitidez"]),
                    res_3d=res_3d,
                )
                verif_dict = res_libre.verificacion_3d.a_dict()
                total_sec = len(res_libre.sectores_objetivo)
                hechas_n = len(res_libre.hechas)
                idx_vis = min(hechas_n, max(0, total_sec - 1))

                self.hud_guia = {
                    "modo_libre": True,
                    "bbox": pista_principal.bbox,
                    "instruccion": res_libre.instruccion,
                    "mensaje": res_libre.mensaje,
                    "coincide": res_libre.coincide,
                    "progreso": res_libre.progreso_total,
                    "indice": idx_vis,
                    "total": total_sec,
                    "hechas": res_libre.hechas,
                    "sectores_objetivo": res_libre.sectores_objetivo,
                    "sector_activo": res_libre.sector_activo,
                    "verificacion_3d": verif_dict,
                }
                orden.update(
                    {
                        "estado": "guiado",
                        "modo_libre": True,
                        "instruccion": res_libre.instruccion,
                        "mensaje": res_libre.mensaje,
                        "coincide": res_libre.coincide,
                        "progreso_sostener": round(res_libre.progreso_total, 2),
                        "muestras_capturadas": hechas_n,
                        "muestras_totales": total_sec,
                        "indice_paso": idx_vis,
                        "total_pasos": total_sec,
                        "hechas": res_libre.hechas,
                        "sectores_objetivo": res_libre.sectores_objetivo,
                        "sector_activo": res_libre.sector_activo,
                        "verificacion_3d": verif_dict,
                    }
                )
                self.repositorio.guardar_estado_runtime("orden_enrolamiento", orden)
                self.fichador.mostrar_mensaje(
                    f"3D {hechas_n}/{total_sec} {res_libre.instruccion[:8]}",
                    res_libre.mensaje[:16],
                )

                if res_libre.capturar and res_libre.sector_captura:
                    es_frente = res_libre.sector_captura == "frente"
                    if es_frente and landmarks:
                        self.estimador_pose.fijar_referencia_frontal(landmarks)
                    embs_multi, emb_ref = self._extraer_embs_alta(
                        frame_bgr, recorte_bgr, pista_principal, landmarks, es_frontal=es_frente
                    )
                    if emb_ref is not None and embs_multi:
                        if len(self.mejores_embs_sector) == 0 and self._abortar_alta_duplicada(
                            nombre_objetivo, emb_ref, clave_res_alta
                        ):
                            return
                        self.mejores_embs_sector[res_libre.sector_captura] = embs_multi

                if res_libre.sector_recien_completado:
                    self.fichador.sonar_beep("ok")

                if res_libre.completado:
                    for sec in res_libre.sectores_objetivo:
                        embs_sec = self.mejores_embs_sector.get(sec, {})
                        for r, vec in embs_sec.items():
                            self.buffers_alta_multires[r].append(vec)
                    guardadas = self._persistir_alta_multiresolucion(nombre_objetivo)
                    msg_ok = (
                        f"Alta 3D de {nombre_objetivo} lista ({guardadas} sectores en EdgeFace-S 112px)."
                        if self.es_modelo_onnx
                        else f"Alta 3D de {nombre_objetivo} lista ({guardadas} sectores en 112, 128, 160 y 224px)."
                    )
                    self.repositorio.guardar_estado_runtime(
                        "orden_enrolamiento",
                        {
                            "activo": False,
                            "nombre": nombre_objetivo,
                            "muestras_totales": total_sec,
                            "muestras_capturadas": guardadas,
                            "estado": "completado",
                            "mensaje": msg_ok,
                        },
                    )
                    self.fichador.cambiar_rgb(16, 185, 129)
                    self.fichador.mostrar_mensaje("ALTA 3D OK", nombre_objetivo[:16])
                    self.fichador.sonar_beep("ok")
                    self.banner_feedback = (msg_ok, (16, 185, 129), time.time() + 4.0)
                    self.nombre_enrolando = None
                    self._limpiar_buffers_alta()
                    self.guia = None
                    self.hud_guia = None
                    self._cerrar_landmarker()
                return

            res_guia = self.guia.actualizar(pose, calidad_ok=calidad["ok"], motivo_calidad=calidad["motivo"])

            self.hud_guia = {
                "bbox": pista_principal.bbox,
                "instruccion": res_guia.instruccion,
                "mensaje": res_guia.mensaje,
                "coincide": res_guia.coincide,
                "progreso": res_guia.progreso_sostener,
                "indice": res_guia.indice,
                "total": res_guia.total,
                "hechas": res_guia.hechas,
            }

            orden.update({
                "estado": "guiado",
                "instruccion": res_guia.instruccion,
                "mensaje": res_guia.mensaje,
                "coincide": res_guia.coincide,
                "progreso_sostener": round(res_guia.progreso_sostener, 2),
                "muestras_capturadas": muestras_actuales,
                "muestras_totales": res_guia.total,
                "indice_paso": res_guia.indice,
                "total_pasos": res_guia.total,
                "hechas": res_guia.hechas,
            })
            self.repositorio.guardar_estado_runtime("orden_enrolamiento", orden)
            self.fichador.mostrar_mensaje(f"P{res_guia.indice+1}/{res_guia.total} {res_guia.instruccion[:10]}", res_guia.mensaje[:16])

            if res_guia.capturar:
                es_frente = res_guia.clave == "frente"
                if es_frente and landmarks:
                    self.estimador_pose.fijar_referencia_frontal(landmarks)

                embs_multi, emb_ref = self._extraer_embs_alta(
                    frame_bgr, recorte_bgr, pista_principal, landmarks, es_frontal=es_frente
                )

                if emb_ref is not None:
                    if muestras_actuales == 0 and self._abortar_alta_duplicada(
                        nombre_objetivo, emb_ref, clave_res_alta
                    ):
                        return

                    for r, vec in embs_multi.items():
                        self.buffers_alta_multires[r].append(vec)
                    self.fichador.sonar_beep("ok")

            if res_guia.completado:
                guardadas = self._persistir_alta_multiresolucion(nombre_objetivo)
                msg_ok = (
                    f"Alta de {nombre_objetivo} lista ({guardadas} poses guardadas en EdgeFace-S 112px)."
                    if self.es_modelo_onnx
                    else f"Alta de {nombre_objetivo} lista ({guardadas} poses guardadas en 112, 128, 160 y 224px)."
                )
                self.repositorio.guardar_estado_runtime(
                    "orden_enrolamiento",
                    {
                        "activo": False,
                        "nombre": nombre_objetivo,
                        "muestras_totales": res_guia.total,
                        "muestras_capturadas": guardadas,
                        "estado": "completado",
                        "mensaje": msg_ok,
                    },
                )
                self.fichador.cambiar_rgb(16, 185, 129)
                self.fichador.mostrar_mensaje("ALTA GUIADA OK", nombre_objetivo[:16])
                self.fichador.sonar_beep("ok")
                self.banner_feedback = (msg_ok, (16, 185, 129), time.time() + 4.0)
                self.nombre_enrolando = None
                self._limpiar_buffers_alta()
                self.guia = None
                self.hud_guia = None
                self._cerrar_landmarker()
        else:
            if frame_idx - self.ultimo_frame_captura_alta < 8:
                return

            embs_multi, emb_ref = self._extraer_embs_alta(
                frame_bgr, recorte_bgr, pista_principal
            )
            if emb_ref is None:
                return

            if muestras_actuales == 0 and self._abortar_alta_duplicada(
                nombre_objetivo, emb_ref, clave_res_alta, muestras_totales=muestras_totales
            ):
                return

            for r, vec in embs_multi.items():
                self.buffers_alta_multires[r].append(vec)
            self.ultimo_frame_captura_alta = frame_idx
            capturadas = len(self.buffers_alta_multires[clave_res_alta])

            if capturadas < muestras_totales:
                orden["muestras_capturadas"] = capturadas
                orden["estado"] = "capturando"
                orden["mensaje"] = (
                    f"Capturando {nombre_objetivo}: muestra {capturadas}/{muestras_totales} (EdgeFace-S 112px 5P+TTA)"
                    if self.es_modelo_onnx
                    else f"Capturando {nombre_objetivo}: muestra {capturadas}/{muestras_totales} (Multi-Res: 112/128/160/224px)"
                )
                self.repositorio.guardar_estado_runtime("orden_enrolamiento", orden)
            else:
                guardadas = self._persistir_alta_multiresolucion(nombre_objetivo)
                msg_ok = (
                    f"Perfil de {nombre_objetivo} guardado ({guardadas} muestras en EdgeFace-S 112px)."
                    if self.es_modelo_onnx
                    else f"Perfil de {nombre_objetivo} guardado ({guardadas} muestras en 112, 128, 160 y 224px)."
                )
                self.repositorio.guardar_estado_runtime(
                    "orden_enrolamiento",
                    {
                        "activo": False,
                        "nombre": nombre_objetivo,
                        "muestras_totales": muestras_totales,
                        "muestras_capturadas": guardadas,
                        "estado": "completado",
                        "mensaje": msg_ok,
                    },
                )
                self.fichador.cambiar_rgb(16, 185, 129)
                self.fichador.mostrar_mensaje("ALTA COMPLETA", nombre_objetivo[:16])
                self.fichador.sonar_beep("ok")
                self.banner_feedback = (msg_ok, (16, 185, 129), time.time() + 4.0)
                self.nombre_enrolando = None
                self._limpiar_buffers_alta()

    def _evaluar_gestos_y_eventos(self, frame_bgr: np.ndarray, estados_presentes: dict[str, Any]) -> None:
        if not self.ultimas_manos_mp or not self.ultimas_manos_mp.gestures:
            for p in self.pistas:
                p.frames_gesto = max(0, p.frames_gesto - 1)
            return

        fh, fw = frame_bgr.shape[:2]
        for idx_mano, lista_gestos in enumerate(self.ultimas_manos_mp.gestures):
            if not lista_gestos or idx_mano >= len(self.ultimas_manos_mp.hand_landmarks):
                continue
            nombre_gesto = lista_gestos[0].category_name
            landmarks = self.ultimas_manos_mp.hand_landmarks[idx_mano]
            muneca = landmarks[0]
            mx, my = int(muneca.x * fw), int(muneca.y * fh)

            cv.circle(frame_bgr, (mx, my), 6, (255, 200, 0), -1)

            if nombre_gesto not in ("Open_Palm", "Thumb_Up"):
                continue

            for pista in self.pistas:
                x, y, w, h = pista.bbox
                cx, cy = pista.centro
                geometria_ok = (abs(mx - cx) < w * 2.4) and (y - int(h * 0.8) <= my <= y + int(h * 2.5))

                if not geometria_ok:
                    continue

                cv.line(frame_bgr, (mx, my), (cx, cy), (16, 220, 130), 2, cv.LINE_AA)
                etiqueta_g = "ENTRADA (Palma)" if nombre_gesto == "Open_Palm" else "SALIDA (Pulgar)"
                cv.putText(
                    frame_bgr,
                    etiqueta_g,
                    (mx - 40, max(25, my - 12)),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (16, 240, 150),
                    2,
                    cv.LINE_AA,
                )

                if not pista.reconocido:
                    continue

                if pista.gesto_actual == nombre_gesto:
                    pista.frames_gesto += 1
                else:
                    pista.gesto_actual = nombre_gesto
                    pista.frames_gesto = 1

                progreso = min(1.0, pista.frames_gesto / float(self.frames_gesto_req))
                ancho_barra = int(w * progreso)
                cv.rectangle(frame_bgr, (x, y - 12), (x + w, y - 4), (40, 40, 40), -1)
                cv.rectangle(frame_bgr, (x, y - 12), (x + ancho_barra, y - 4), (0, 230, 140), -1)

                if pista.frames_gesto >= self.frames_gesto_req:
                    pista.frames_gesto = 0
                    ahora_ts = time.time()
                    ult = self.ultimo_disparo_por_persona.get(pista.nombre, 0.0)
                    if ahora_ts - ult < self.cooldown_seg:
                        continue

                    esta_dentro = pista.nombre in estados_presentes
                    tipo_ev = "entrada" if nombre_gesto == "Open_Palm" else "salida"

                    if tipo_ev == "entrada" and esta_dentro:
                        self.banner_feedback = (f"{pista.nombre} ya figura DENTRO del LIS", (230, 160, 20), ahora_ts + 2.5)
                        self.ultimo_disparo_por_persona[pista.nombre] = ahora_ts
                        continue
                    if tipo_ev == "salida" and not esta_dentro:
                        self.banner_feedback = (f"{pista.nombre} ya figura FUERA del LIS", (230, 160, 20), ahora_ts + 2.5)
                        self.ultimo_disparo_por_persona[pista.nombre] = ahora_ts
                        continue

                    evento = crear_evento(
                        tipo=tipo_ev,
                        origen="pipeline-facial",
                        metodo="cara+gesto",
                        persona_id=pista.nombre,
                        distancia=pista.distancia,
                        meta={
                            "nombre": pista.nombre,
                            "proyecto": self.proyecto,
                            "umbral": self.umbral,
                            "modelo": self.modelo_activo,
                            "resolucion": self.resolucion_recorte,
                        },
                    )
                    self.repositorio.registrar_evento(evento)
                    self.repositorio.registrar_telemetria_shadow(
                        modo="LIS",
                        persona_id=pista.nombre,
                        metodo="cara+gesto",
                        pistas_activas=len(self.pistas),
                        dist_primero=pista.distancia,
                        dist_segundo=pista.distancia_segundo,
                        margen=pista.margen,
                        calidad=pista.ultima_nitidez,
                        brillo=pista.ultimo_brillo,
                        decision_shadow="confirmado_gesto",
                        meta={
                            "resolucion": self.resolucion_recorte,
                            "top_k": pista.buffer_top3.cantidad,
                            "tipo_evento": tipo_ev,
                        },
                    )
                    self.fichador.notificar_evento_acceso(pista.nombre, tipo_ev, pista.distancia)
                    self.ultimo_disparo_por_persona[pista.nombre] = ahora_ts
                    color_b = (16, 185, 129) if tipo_ev == "entrada" else (235, 130, 50)
                    self.banner_feedback = (
                        f"{tipo_ev.upper()} REGISTRADA: {pista.nombre} (d={pista.distancia:.2f})",
                        color_b,
                        ahora_ts + 3.5,
                    )
                    # Tras confirmar con gesto, programar vuelta a Standby apenas concluya el feedback
                    self.tiempo_expiracion_standby = min(self.tiempo_expiracion_standby, ahora_ts + 3.5)
                    logging.info("Evento %s registrado para %s (d=%.3f, res=%dpx)", tipo_ev, pista.nombre, pista.distancia, self.resolucion_recorte)

    def _dibujar_hud(self, frame_bgr: np.ndarray, fps: float, presentes: dict[str, Any]) -> None:
        fh, fw = frame_bgr.shape[:2]

        if self.standby:
            # Fondo Blueprint CAD Making Software (Navy profundo BGR: 30, 16, 10 -> RGB: #0A101E)
            frame_bgr[:] = (30, 16, 10)

            # Cuadrícula milimetrada técnica CAD (líneas menores cada 32px)
            color_grid_menor = (46, 26, 16)
            for gx in range(0, fw, 32):
                cv.line(frame_bgr, (gx, 0), (gx, fh), color_grid_menor, 1)
            for gy in range(0, fh, 32):
                cv.line(frame_bgr, (0, gy), (fw, gy), color_grid_menor, 1)

            # Líneas mayores cada 128px
            color_grid_mayor = (68, 38, 22)
            for gx in range(0, fw, 128):
                cv.line(frame_bgr, (gx, 0), (gx, fh), color_grid_mayor, 1)
            for gy in range(0, fh, 128):
                cv.line(frame_bgr, (0, gy), (fw, gy), color_grid_mayor, 1)

            # Marco perimetral técnico con marcas de esquina (Corner ticks)
            color_blueprint = (244, 80, 34)  # #2250F4 en BGR (Azul cobalto eléctrico)
            color_blueprint_suave = (160, 60, 24)
            m = 18
            cv.rectangle(frame_bgr, (m, m), (fw - m, fh - m), color_blueprint_suave, 1)
            tl = 14
            cv.line(frame_bgr, (m, m), (m + tl, m), color_blueprint, 2)
            cv.line(frame_bgr, (m, m), (m, m + tl), color_blueprint, 2)
            cv.line(frame_bgr, (fw - m, m), (fw - m - tl, m), color_blueprint, 2)
            cv.line(frame_bgr, (fw - m, m), (fw - m, m + tl), color_blueprint, 2)
            cv.line(frame_bgr, (m, fh - m), (m + tl, fh - m), color_blueprint, 2)
            cv.line(frame_bgr, (m, fh - m), (m, fh - m - tl), color_blueprint, 2)
            cv.line(frame_bgr, (fw - m, fh - m), (fw - m - tl, fh - m), color_blueprint, 2)
            cv.line(frame_bgr, (fw - m, fh - m), (fw - m, fh - m - tl), color_blueprint, 2)

            # Barra superior informativa estilo cota técnica
            cv.putText(
                frame_bgr,
                "LIS-VISION // FIG_000 · ARCHITECTURE STAND-BY (BAJO CONSUMO)",
                (m + 10, m + 22),
                cv.FONT_HERSHEY_SIMPLEX,
                0.44,
                (255, 120, 50),
                1,
                cv.LINE_AA,
            )
            cv.putText(
                frame_bgr,
                "[ INFERENCIA: 0.0 FPS · SENSOR LISTO ]",
                (max(m + 10, fw - m - 280), m + 22),
                cv.FONT_HERSHEY_SIMPLEX,
                0.40,
                (190, 175, 160),
                1,
                cv.LINE_AA,
            )

            # Tarjeta central destacada
            card_w, card_h = min(540, fw - 60), 156
            cx, cy = fw // 2, fh // 2
            x1, y1 = cx - card_w // 2, cy - card_h // 2
            x2, y2 = x1 + card_w, y1 + card_h

            cv.rectangle(frame_bgr, (x1, y1), (x2, y2), (20, 12, 7), -1)
            cv.rectangle(frame_bgr, (x1, y1), (x2, y2), color_blueprint, 2)
            cv.rectangle(frame_bgr, (x1 + 4, y1 + 4), (x2 - 4, y2 - 4), color_blueprint_suave, 1)

            # Línea divisoria interna
            cv.line(frame_bgr, (x1 + 16, y1 + 44), (x2 - 16, y1 + 44), (100, 50, 28), 1)

            cv.putText(
                frame_bgr,
                "[ SISTEMA EN REPOSO · STAND-BY ]",
                (cx - 150, y1 + 32),
                cv.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 130, 55),
                2,
                cv.LINE_AA,
            )
            cv.putText(
                frame_bgr,
                "TOQUE EL SENSOR TACTIL (D2) PARA ACTIVAR",
                (cx - 208, y1 + 78),
                cv.FONT_HERSHEY_SIMPLEX,
                0.50,
                (140, 240, 60),
                2,
                cv.LINE_AA,
            )
            cv.putText(
                frame_bgr,
                "Ventana activa de escaneo biometrico: 25 segundos",
                (cx - 175, y1 + 108),
                cv.FONT_HERSHEY_SIMPLEX,
                0.42,
                (215, 215, 210),
                1,
                cv.LINE_AA,
            )
            etiqueta_motor_sb = "EDGEFACE-S 512-D (5P+TTA)" if self.es_modelo_onnx else "FACENET 512-D"
            cv.putText(
                frame_bgr,
                f"PIPELINE: BLAZEFACE CPU + {etiqueta_motor_sb} | WAL PERSISTENCE",
                (cx - 215, y1 + 134),
                cv.FONT_HERSHEY_SIMPLEX,
                0.36,
                (244, 90, 40),
                1,
                cv.LINE_AA,
            )

            # Pie técnico dentro de la pantalla
            cv.putText(
                frame_bgr,
                "[ BLAZEFACE + EDGEFACE-S 512-D ]" if self.es_modelo_onnx else "[ BLAZEFACE + VGGFACE2 512-D ]",
                (m + 10, fh - m - 10),
                cv.FONT_HERSHEY_SIMPLEX,
                0.40,
                (220, 110, 45),
                1,
                cv.LINE_AA,
            )
            cv.putText(
                frame_bgr,
                "[ PALMA: INGRESO  |  PULGAR: EGRESO ]",
                (max(m + 10, fw - m - 270), fh - m - 10),
                cv.FONT_HERSHEY_SIMPLEX,
                0.40,
                (220, 110, 45),
                1,
                cv.LINE_AA,
            )
            return

        overlay = frame_bgr.copy()
        cv.rectangle(overlay, (0, 0), (fw, 42), (30, 16, 10), -1)
        cv.addWeighted(overlay, 0.85, frame_bgr, 0.15, 0, frame_bgr)
        cv.line(frame_bgr, (0, 42), (fw, 42), (244, 80, 34), 1)

        seg_rest = max(0, int(self.tiempo_expiracion_standby - time.time()))
        fuente_corta = str(self.fuente_camara)[:12]
        motor_idx = "VEC" if self.repositorio.sqlite_vec_activo else "RAM"
        motor_hdr = "EDGEFACE-S" if self.es_modelo_onnx else "FACENET"
        texto_hdr = (
            f"LIS-{motor_hdr} {motor_idx} | FPS: {fps:.1f} | ACTIVO: {seg_rest}s | "
            f"CAM: {fuente_corta} | EN SALA: {len(presentes)} | d<{self.umbral:.2f}"
        )
        cv.putText(frame_bgr, texto_hdr, (14, 28), cv.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 250), 1, cv.LINE_AA)

        for pista in self.pistas:
            x, y, w, h = pista.bbox
            if pista.frames_estables < self.frames_estable_req:
                color = (40, 200, 250)
                etiqueta_sup = f"Estabilizando ({pista.frames_estables}/{self.frames_estable_req})"
                etiqueta_inf = "Calculando embedding..."
                etiqueta_extra = ""
            elif pista.reconocido:
                color = (16, 200, 120)
                estado_str = "DENTRO" if pista.nombre in presentes else "FUERA"
                etiqueta_sup = f"{pista.nombre} [{estado_str}]"
                etiqueta_inf = f"d: {pista.distancia:.2f} / umbral: {self.umbral:.2f} ({self.resolucion_recorte}px)"
                if pista.segundo_candidato and pista.distancia_segundo is not None:
                    m_str = f"{pista.margen:.2f}" if pista.margen is not None else "-"
                    etiqueta_extra = (
                        f"2do: {pista.segundo_candidato[:14]} ({pista.distancia_segundo:.2f}) | M:{m_str} | Top3:{pista.buffer_top3.cantidad}/3"
                    )
                else:
                    etiqueta_extra = f"Top3:{pista.buffer_top3.cantidad}/3 | 1 perfil en galeria"
            else:
                color = (60, 65, 235)
                etiqueta_sup = "Desconocido"
                etiqueta_inf = f"d: {pista.distancia:.2f} (umbral: {self.umbral:.2f} | {self.resolucion_recorte}px)"
                if pista.segundo_candidato and pista.distancia_segundo is not None:
                    c1 = pista.candidato_mas_cercano or "?"
                    etiqueta_extra = (
                        f"1ro: {c1[:11]} ({pista.distancia:.2f}) | 2do: {pista.segundo_candidato[:11]} ({pista.distancia_segundo:.2f})"
                    )
                else:
                    etiqueta_extra = f"Top3:{pista.buffer_top3.cantidad}/3"

            ancho_badge = max(w, 210)
            cv.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)
            cv.rectangle(frame_bgr, (x, max(45, y - 30)), (x + ancho_badge, y), color, -1)
            cv.putText(
                frame_bgr,
                _ascii_seguro(etiqueta_sup),
                (x + 6, max(62, y - 9)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
                cv.LINE_AA,
            )
            y_inf = min(fh - (24 if etiqueta_extra else 10), y + h + 18)
            cv.putText(
                frame_bgr,
                _ascii_seguro(etiqueta_inf),
                (x, y_inf),
                cv.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                2,
                cv.LINE_AA,
            )
            if etiqueta_extra:
                cv.putText(
                    frame_bgr,
                    _ascii_seguro(etiqueta_extra),
                    (x, min(fh - 6, y_inf + 16)),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    (220, 225, 235),
                    1,
                    cv.LINE_AA,
                )
            if pista.antispoof_3d is not None:
                r3d = pista.antispoof_3d
                if r3d.es_real is True:
                    col_3d = (40, 230, 120)
                    txt_3d = f"3D: REAL ({r3d.distancia_media_mm / 10.0:.0f}cm | std:{r3d.desvio_plano_mm:.1f} | N:{r3d.relieve_nariz_mm:+.1f}mm)"
                elif r3d.es_real is False:
                    col_3d = (60, 70, 245)
                    txt_3d = f"3D: SPOOF PLANO ({r3d.distancia_media_mm / 10.0:.0f}cm | std:{r3d.desvio_plano_mm:.1f})"
                else:
                    col_3d = (0, 200, 240)
                    txt_3d = "3D: SIN PROFUNDIDAD"
                y_3d = min(fh - 6, y_inf + (32 if etiqueta_extra else 16))
                cv.putText(
                    frame_bgr,
                    _ascii_seguro(txt_3d),
                    (x, y_3d),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    col_3d,
                    1,
                    cv.LINE_AA,
                )

        if self.hud_guia:
            bx, by, bw, bh = self.hud_guia["bbox"]
            cx, cy = bx + bw // 2, by + bh // 2
            rx, ry = int(bw * 0.65), int(bh * 0.85)
            col_g = (16, 225, 130) if self.hud_guia.get("coincide") else (225, 180, 20)
            inst = _ascii_seguro(str(self.hud_guia.get("instruccion", "")))
            mens = _ascii_seguro(str(self.hud_guia.get("mensaje", "")))

            if self.hud_guia.get("modo_libre"):
                hechas_set = set(self.hud_guia.get("hechas") or [])
                sec_act = self.hud_guia.get("sector_activo")
                arcos = (
                    ("arriba", 232, 308),
                    ("derecha", 322, 398),
                    ("abajo", 52, 128),
                    ("izquierda", 142, 218),
                )
                for sec_nom, a0, a1 in arcos:
                    if sec_nom not in (self.hud_guia.get("sectores_objetivo") or ()):
                        continue
                    col_arc = (
                        (16, 225, 130)
                        if sec_nom in hechas_set
                        else ((255, 180, 30) if sec_nom == sec_act else (90, 95, 110))
                    )
                    cv.ellipse(frame_bgr, (cx, cy), (rx + 6, ry + 6), 0, a0, a1, col_arc, 4, cv.LINE_AA)
                col_cen = (
                    (16, 225, 130)
                    if "frente" in hechas_set
                    else ((255, 180, 30) if sec_act == "frente" else (110, 115, 130))
                )
                cv.ellipse(frame_bgr, (cx, cy), (rx, ry), 0, 0, 360, col_cen, 2, cv.LINE_AA)

                hechas_n = len(hechas_set)
                tot_p = int(self.hud_guia.get("total", 5))
                cv.putText(frame_bgr, f"[3D {hechas_n}/{tot_p}] {inst}", (max(16, cx - 135), max(60, by - 40)), cv.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv.LINE_AA)
                cv.putText(frame_bgr, mens, (max(16, cx - 135), max(80, by - 16)), cv.FONT_HERSHEY_SIMPLEX, 0.45, col_g, 1, cv.LINE_AA)
                v3d = self.hud_guia.get("verificacion_3d") or {}
                if v3d.get("tiene_profundidad"):
                    col_k = (40, 230, 120) if v3d.get("ok") else (60, 80, 245)
                    txt_k = _ascii_seguro(str(v3d.get("mensaje", "")))
                    cv.putText(frame_bgr, txt_k, (max(16, cx - 140), min(fh - 42, cy + ry + 22)), cv.FONT_HERSHEY_SIMPLEX, 0.44, col_k, 1, cv.LINE_AA)
            else:
                cv.ellipse(frame_bgr, (cx, cy), (rx, ry), 0, 0, 360, col_g, 2, cv.LINE_AA)
                prog = float(self.hud_guia.get("progreso", 0.0))
                if prog > 0:
                    cv.ellipse(frame_bgr, (cx, cy), (rx + 6, ry + 6), 0, -90, -90 + int(360 * prog), (0, 240, 160), 4, cv.LINE_AA)
                idx_p = int(self.hud_guia.get("indice", 0)) + 1
                tot_p = int(self.hud_guia.get("total", 5))
                cv.putText(frame_bgr, f"[{idx_p}/{tot_p}] {inst}", (max(16, cx - 120), max(60, by - 40)), cv.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv.LINE_AA)
                cv.putText(frame_bgr, mens, (max(16, cx - 120), max(80, by - 16)), cv.FONT_HERSHEY_SIMPLEX, 0.48, col_g, 1, cv.LINE_AA)

        if self.nombre_enrolando:
            orden = self.repositorio.leer_estado_runtime("orden_enrolamiento", {})
            msg = _ascii_seguro(orden.get("mensaje", f"Captura biometrica: {self.nombre_enrolando}..."))
            cv.rectangle(frame_bgr, (0, fh - 36), (fw, fh), (15, 110, 210), -1)
            cv.putText(frame_bgr, msg, (16, fh - 12), cv.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv.LINE_AA)
        elif self.banner_feedback and time.time() < self.banner_feedback[2]:
            msg, col, _ = self.banner_feedback
            cv.rectangle(frame_bgr, (0, fh - 36), (fw, fh), col, -1)
            cv.putText(frame_bgr, _ascii_seguro(msg), (16, fh - 12), cv.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv.LINE_AA)

    def ejecutar(self) -> None:
        BaseOptions = mp.tasks.BaseOptions
        FaceDetector = mp.tasks.vision.FaceDetector
        FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
        GestureRecognizer = mp.tasks.vision.GestureRecognizer
        GestureRecognizerOptions = mp.tasks.vision.GestureRecognizerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        opciones_caras = FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(self.ruta_modelo_caras)),
            running_mode=VisionRunningMode.VIDEO,
        )
        opciones_manos = GestureRecognizerOptions(
            base_options=BaseOptions(model_asset_path=str(self.ruta_modelo_manos)),
            running_mode=VisionRunningMode.VIDEO,
        )

        cap = self._abrir_camara()
        fps_actual = 25.0
        t_prev = time.perf_counter()
        frame_idx = 0
        ultimo_ts_ms = 0
        fallos_camara = 0
        ultimo_reintento_cam = 0.0
        ultimo_depth_publicado: bool | None = None
        forzar_sondeo_standby = True
        standby_dibujado = False
        lienzo_standby = np.zeros((480, 640, 3), dtype=np.uint8)
        ruta_frame_subido = PROYECTO_DIR / "datos" / "frame_subido.jpg"
        orden_alta: dict[str, Any] = {}
        touch_remoto: dict[str, Any] = {}
        ultima_firma_eventos = self.repositorio.firma_eventos()
        presentes: dict[str, Any] = derivar_estado(
            self.repositorio.listar_eventos(desde_seq=0, limite=2000)
        )["presentes"]

        with (
            FaceDetector.create_from_options(opciones_caras) as detector_caras,
            GestureRecognizer.create_from_options(opciones_manos) as reconocedor_manos,
        ):
            while True:
                frame_idx += 1

                if frame_idx == 1 or frame_idx % 8 == 0 or self.nombre_enrolando is not None:
                    rt_all = self.repositorio.leer_todos_estados_runtime()
                    orden_alta = rt_all.get("orden_enrolamiento", {})
                    touch_remoto = rt_all.get("touch_wake", {})
                    orden_cam = rt_all.get("orden_camara", {})
                    cfg_rec = rt_all.get("config_reconocimiento", {})
                    if cfg_rec and not self.es_modelo_onnx:
                        res_sol = int(cfg_rec.get("resolucion", self.resolucion_recorte))
                        if res_sol in RESOLUCIONES_SOPORTADAS and res_sol != self.resolucion_recorte:
                            self.resolucion_recorte = res_sol
                            self.extractor.fijar_resolucion(res_sol)
                            self.pistas.clear()
                    capa_orden = str(orden_cam.get("capa_kinect", self.capa_kinect)).strip().lower()
                    if capa_orden in CAPAS_KINECT_VALIDAS:
                        self.capa_kinect = capa_orden
                    fuente_orden = orden_cam.get("fuente")
                    if fuente_orden is not None and str(fuente_orden).strip() != str(self.fuente_camara).strip():
                        logging.info("Cambio de cámara solicitado vía Web: %s -> %s", self.fuente_camara, fuente_orden)
                        nueva_norm = normalizar_origen_camara(fuente_orden)
                        self.fuente_camara = fuente_orden
                        if isinstance(cap, AdaptadorKinectOpenCV) and nueva_norm in ("kinect_rgb", "kinect_ir"):
                            try:
                                cap.cambiar_modo("ir" if nueva_norm == "kinect_ir" else "rgb")
                            except Exception as exc:
                                logging.warning("Fallo al alternar modo Kinect (%s): %s", nueva_norm, exc)
                                cap.release()
                                cap = self._abrir_camara()
                        else:
                            if cap and cap.isOpened():
                                cap.release()
                            cap = self._abrir_camara()
                        forzar_sondeo_standby = True
                        self._publicar_estado_camara(fps_actual)

                if frame_idx % 20 == 1:
                    firma_actual = self.repositorio.firma_eventos()
                    if firma_actual != ultima_firma_eventos:
                        presentes = derivar_estado(
                            self.repositorio.listar_eventos(desde_seq=0, limite=1000)
                        )["presentes"]
                        ultima_firma_eventos = firma_actual

                if orden_alta.get("activo"):
                    if self.standby:
                        self._despertar_sistema(segundos=45.0)
                        standby_dibujado = False
                elif touch_remoto.get("activo") and self.standby:
                    touch_remoto["activo"] = False
                    self.repositorio.guardar_estado_runtime("touch_wake", {"activo": False, "t": time.time()})
                    self._despertar_sistema(segundos=self.tiempo_standby_cfg)
                    standby_dibujado = False

                # Control de expiración del tiempo activo de Stand-by
                if not self.standby and not orden_alta.get("activo"):
                    if time.time() > self.tiempo_expiracion_standby:
                        self._entrar_en_standby()
                        standby_dibujado = False
                        if isinstance(cap, AdaptadorKinectOpenCV):
                            cap.pausar()

                es_navegador = str(self.fuente_camara).lower() == "navegador"
                es_kinect = isinstance(cap, AdaptadorKinectOpenCV)
                necesita_captura = (
                    (not self.standby)
                    or forzar_sondeo_standby
                    or (frame_idx == 1)
                    or (not es_kinect and frame_idx % 25 == 0)
                )

                depth_mm: np.ndarray | None = None
                if not necesita_captura:
                    ok = True
                    frame = lienzo_standby
                    depth_mm = self.ultimo_depth_mm
                elif es_navegador:
                    raw_subido = obtener_frame_subido_jpeg()
                    if raw_subido:
                        try:
                            arr = np.frombuffer(raw_subido, dtype=np.uint8)
                            frame = cv.imdecode(arr, cv.IMREAD_COLOR)
                            ok = frame is not None
                        except Exception:
                            ok, frame = False, None
                    elif ruta_frame_subido.exists() and ruta_frame_subido.stat().st_size > 100:
                        try:
                            frame = cv.imread(str(ruta_frame_subido))
                            ok = frame is not None
                        except Exception:
                            ok, frame = False, None
                    else:
                        ok, frame = False, None
                else:
                    ok, frame = cap.read() if (cap and cap.isOpened()) else (False, None)
                    if ok and frame is not None:
                        depth_mm = getattr(cap, "ultimo_depth_mm", None)
                        if fallos_camara >= 5:
                            logging.info("Cámara reconectada exitosamente en %s.", self.fuente_camara)
                        fallos_camara = 0
                    else:
                        fallos_camara += 1
                        if fallos_camara >= 10 and (time.time() - ultimo_reintento_cam) >= 4.0:
                            ultimo_reintento_cam = time.time()
                            logging.warning("Señal de cámara perdida (%s); reintentando reconexión...", self.fuente_camara)
                            if cap and cap.isOpened():
                                cap.release()
                            cap = self._abrir_camara()
                            fallos_camara = 0

                if not necesita_captura:
                    pass
                elif not ok or frame is None:
                    depth_mm = None
                    frame = np.full((480, 640, 3), (18, 20, 26), dtype=np.uint8)
                    cv.rectangle(frame, (48, 68), (592, 432), (38, 43, 56), 1)
                    cv.putText(
                        frame,
                        "SIN SENAL DE VIDEO EN FUENTE SELECCIONADA",
                        (72, 235),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.58,
                        (210, 218, 230),
                        1,
                        cv.LINE_AA,
                    )
                    time.sleep(0.05)
                else:
                    if self.espejo and not es_navegador:
                        frame = cv.flip(frame, 1)
                        if depth_mm is not None:
                            depth_mm = cv.flip(depth_mm, 1)

                forzar_sondeo_standby = False
                self.ultimo_depth_mm = depth_mm

                t_now = time.perf_counter()
                dt = max(1e-4, t_now - t_prev)
                t_prev = t_now
                fps_actual = 0.9 * fps_actual + 0.1 * (1.0 / dt)

                if frame_idx % 150 == 0:
                    self._recargar_galerias()

                # Si estamos en modo Stand-by: no inferir ni redibujar Blueprint/JPEG en cada tick
                if self.standby:
                    if isinstance(cap, AdaptadorKinectOpenCV) and not cap.pausado:
                        cap.pausar()
                    depth_activo_ahora = depth_mm is not None
                    if frame_idx == 1 or frame_idx % 10 == 0 or depth_activo_ahora != ultimo_depth_publicado:
                        self._publicar_estado_camara(0.0)
                        ultimo_depth_publicado = depth_activo_ahora
                    if (not standby_dibujado) or (frame_idx % 50 == 0):
                        self._dibujar_hud(lienzo_standby, 0.0, presentes)
                        guardar_frame_jpeg(lienzo_standby, calidad=75)
                        try:
                            ok_jpg, buf = cv.imencode(".jpg", lienzo_standby, [int(cv.IMWRITE_JPEG_QUALITY), 75])
                            if ok_jpg:
                                guardar_frame_disco_seguro(buf.tobytes(), self.ruta_frame_compartido)
                        except Exception:
                            pass
                        if self.mostrar_ventana:
                            cv.imshow("LIS - Reconocimiento Facial y Gestos", lienzo_standby)
                        standby_dibujado = True
                    if self.mostrar_ventana:
                        if cv.waitKey(100) & 0xFF == 27:
                            break
                    else:
                        time.sleep(0.10)
                    continue

                rgb = np.ascontiguousarray(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = max(ultimo_ts_ms + 1, int(time.time() * 1000))
                ultimo_ts_ms = ts_ms

                self.ultimas_caras_mp = detector_caras.detect_for_video(mp_img, ts_ms)
                if self.nombre_enrolando is None:
                    if frame_idx % 2 == 0 or self.ultimas_manos_mp is None:
                        self.ultimas_manos_mp = reconocedor_manos.recognize_for_video(mp_img, ts_ms)
                else:
                    self.ultimas_manos_mp = None

                cajas: list[tuple[int, int, int, int]] = []
                detecciones_mp: list[Any] = []
                if self.ultimas_caras_mp and self.ultimas_caras_mp.detections:
                    for det in self.ultimas_caras_mp.detections:
                        bb = det.bounding_box
                        cajas.append((int(bb.origin_x), int(bb.origin_y), int(bb.width), int(bb.height)))
                        detecciones_mp.append(det)

                self._actualizar_pistas(frame, cajas, detecciones_mp=detecciones_mp)
                self._procesar_enrolamiento_activo(frame, frame_idx, depth_mm=depth_mm)

                self._evaluar_gestos_y_eventos(frame, presentes)
                for pista in self.pistas:
                    pista.antispoof_3d = (
                        evaluar_antispoof_3d(depth_mm, pista.bbox) if depth_mm is not None else None
                    )
                if depth_mm is not None and self.capa_kinect != "ninguna":
                    frame = aplicar_capa_kinect(
                        frame,
                        depth_mm,
                        self.capa_kinect,
                        cajas=[p.bbox for p in self.pistas],
                    )
                self._dibujar_hud(frame, fps_actual, presentes)

                if frame_idx % 2 == 0:
                    guardar_frame_jpeg(frame, calidad=80)
                if frame_idx % 30 == 0:
                    try:
                        ok_jpg, buf = cv.imencode(".jpg", frame, [int(cv.IMWRITE_JPEG_QUALITY), 80])
                        if ok_jpg:
                            guardar_frame_disco_seguro(buf.tobytes(), self.ruta_frame_compartido)
                    except Exception:
                        pass

                if frame_idx == 1 or frame_idx % 15 == 0 or (depth_mm is not None) != ultimo_depth_publicado:
                    self._publicar_estado_camara(fps_actual)
                    ultimo_depth_publicado = depth_mm is not None

                if self.mostrar_ventana:
                    cv.imshow("LIS - Reconocimiento Facial y Gestos", frame)
                    tecla = cv.waitKey(1) & 0xFF
                    if tecla == 27:
                        break
                else:
                    time.sleep(0.01)

        self._cerrar_landmarker()
        cap.release()
        if self.mostrar_ventana:
            cv.destroyAllWindows()


if __name__ == "__main__":
    pipeline = PipelineReconocimientoLIS()
    pipeline.ejecutar()