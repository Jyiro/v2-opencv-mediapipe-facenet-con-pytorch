from __future__ import annotations
from datetime import datetime, timezone
import json
import logging
import os
import sys
import threading
import time
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11 (ej. Linux Mint 21 / Python 3.10)
    import tomli as tomllib  # type: ignore[import-not-found,no-redef]
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

PROYECTO_DIR = Path(__file__).resolve().parent.parent
if str(PROYECTO_DIR) not in sys.path:
    sys.path.insert(0, str(PROYECTO_DIR))

from hardware.serie import ClienteFichadorSerie
from hardware.camara import (
    guardar_frame_disco_seguro,
    guardar_frame_subido_jpeg,
    obtener_frame_jpeg,
    obtener_preview_pruebas_jpeg,
)
from nucleo.auth import GestorSesiones, validar_formato_pin
from nucleo.base_datos import RepositorioLIS, normalizar_slug
from nucleo.eventos import (
    _parse_iso,
    ahora_iso,
    calcular_estadisticas_reales,
    crear_evento,
    derivar_estado,
    exportar_estadisticas_csv,
    validar_evento,
)

RUTA_JSONL = PROYECTO_DIR / "datos" / "portero_eventos.jsonl"
RUTA_TABLERO = PROYECTO_DIR / "tablero" / "index.html"
RUTA_KIOSCO = PROYECTO_DIR / "tablero" / "kiosco.html"
RUTA_FRAME = PROYECTO_DIR / "datos" / "ultimo_frame.jpg"

repositorio = RepositorioLIS()
fichador = ClienteFichadorSerie(repositorio=repositorio)
gestor_sesiones = GestorSesiones()
_mant_lock = threading.Lock()
_mant_detener: threading.Event | None = None
_mant_hilo: threading.Thread | None = None


def leer_config_portero() -> dict[str, Any]:
    """Lee parámetros del servidor desde config.toml sin requerir dependencias externas."""
    ruta = PROYECTO_DIR / "config.toml"
    if not ruta.exists():
        return {}
    try:
        with open(ruta, "rb") as f:
            return dict(tomllib.load(f).get("parametros", {}))
    except Exception:
        return {}


def leer_encargado_inicial() -> dict[str, Any]:
    """Lee la configuración opcional [encargado_inicial] (con pin_hash scrypt) desde config.toml."""
    ruta = PROYECTO_DIR / "config.toml"
    if not ruta.exists():
        return {}
    try:
        with open(ruta, "rb") as f:
            return dict(tomllib.load(f).get("encargado_inicial", {}))
    except Exception:
        return {}


def asegurar_encargado_inicial(repo: RepositorioLIS | None = None) -> bool:
    """Siembra al Encargado inicial en la BD productiva cuando no existen encargados cargados."""
    r = repo or repositorio
    try:
        ruta_prod = (PROYECTO_DIR / "datos" / "lis_maestra.db").resolve()
        if Path(r.ruta_db).resolve() != ruta_prod:
            return False
    except Exception:
        return False

    if r.hay_encargados():
        return False

    cfg = leer_encargado_inicial()
    nombre = str(cfg.get("nombre") or "").strip()
    legajo = str(cfg.get("legajo") or "").strip()
    pin_hash = str(cfg.get("pin_hash") or "").strip()
    rol = str(cfg.get("rol") or "Encargado").strip() or "Encargado"
    proyecto = str(cfg.get("proyecto") or "LIS").strip() or "LIS"
    if not (nombre and legajo and pin_hash.startswith("scrypt$")):
        return False

    perfil = r.crear_o_actualizar_persona(
        nombre=nombre,
        rol=rol,
        proyecto=proyecto,
        legajo=legajo,
        pin=None,
        pin_pendiente=True,
        estado_alta="aprobada",
    )
    with r._conectar() as conn:
        conn.execute(
            "UPDATE personas SET pin_hash = ?, pin = '***', pin_pendiente = 0, "
            "estado_alta = 'aprobada', rol = ? WHERE id = ?",
            (pin_hash, rol, perfil["id"]),
        )
    return True


def _es_evento_de_hoy(ev: dict[str, Any]) -> bool:
    t_str = str(ev.get("t") or "")
    if not t_str:
        return False
    hoy_local = datetime.now().astimezone().date()
    try:
        return _parse_iso(t_str).astimezone().date() == hoy_local
    except Exception:
        return t_str.startswith(datetime.now(timezone.utc).strftime("%Y-%m-%d"))


def _iniciar_hilo_mantenimiento(intervalo_seg: float | None = None) -> None:
    """Inicia demonio periódico cada ~5 min: checkpoint WAL, limpieza de fotos vencidas y backup rotativo."""
    global _mant_detener, _mant_hilo
    cfg = leer_config_portero()
    intervalo = max(30.0, float(intervalo_seg or cfg.get("intervalo_mantenimiento_segundos", 300)))
    with _mant_lock:
        if _mant_hilo is not None and _mant_hilo.is_alive():
            return
        evento_stop = threading.Event()
        _mant_detener = evento_stop

        def _loop() -> None:
            while not evento_stop.wait(intervalo):
                try:
                    repositorio.hacer_checkpoint_wal()
                    repositorio.limpiar_fotos_pendientes_expiradas()
                    repositorio.crear_backup_rotativo()
                except Exception:
                    logging.debug("Error en mantenimiento periódico de BD", exc_info=True)

        _mant_hilo = threading.Thread(target=_loop, daemon=True, name="MantenimientoBD-LIS")
        _mant_hilo.start()


def _detener_hilo_mantenimiento() -> None:
    global _mant_detener, _mant_hilo
    with _mant_lock:
        if _mant_detener is not None:
            _mant_detener.set()
            _mant_detener = None
        _mant_hilo = None


class GestorEventosPortero:
    def __init__(
        self,
        ruta_jsonl: Path | str | None = None,
        repositorio_db: RepositorioLIS | None = None,
    ) -> None:
        self.ruta_jsonl = Path(ruta_jsonl) if ruta_jsonl else RUTA_JSONL
        self.repo = repositorio_db
        self.lock = threading.Lock()
        self.ruta_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if not self.ruta_jsonl.exists():
            self.ruta_jsonl.touch()

    def registrar_eventos(self, lista_eventos: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
        with self.lock:
            ids_existentes = set()
            if self.ruta_jsonl.exists():
                with open(self.ruta_jsonl, "r", encoding="utf-8") as f:
                    for linea in f:
                        l = linea.strip()
                        if l:
                            try:
                                ev = json.loads(l)
                                if "id" in ev:
                                    ids_existentes.add(ev["id"])
                            except Exception:
                                pass
            aceptados: list[str] = []
            duplicados: list[str] = []

            with open(self.ruta_jsonl, "a", encoding="utf-8") as f:
                for item in lista_eventos:
                    ev_id = item.get("id")
                    if not ev_id or not validar_evento(item):
                        continue
                    if ev_id in ids_existentes:
                        duplicados.append(ev_id)
                        continue
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    aceptados.append(ev_id)
                    ids_existentes.add(ev_id)
                    repo_dest = self.repo or (repositorio if self.ruta_jsonl == RUTA_JSONL else None)
                    if repo_dest is not None:
                        try:
                            repo_dest.registrar_evento(item)
                        except Exception:
                            pass
                f.flush()
                os.fsync(f.fileno())
            return aceptados, duplicados

    def todos_los_eventos(self) -> list[dict[str, Any]]:
        with self.lock:
            if self.ruta_jsonl == RUTA_JSONL:
                return asegurar_jsonl_sincronizado()
            eventos: list[dict[str, Any]] = []
            ids: set[str] = set()
            if self.ruta_jsonl.exists():
                with open(self.ruta_jsonl, "r", encoding="utf-8") as f:
                    for linea in f:
                        l = linea.strip()
                        if l:
                            try:
                                ev = json.loads(l)
                                if validar_evento(ev) and ev["id"] not in ids:
                                    eventos.append(ev)
                                    ids.add(ev["id"])
                            except Exception:
                                pass
            return eventos

    def total_eventos(self) -> int:
        return len(self.todos_los_eventos())

    def cursor_actual(self) -> int:
        return self.total_eventos()

    def obtener_desde(self, cursor: int) -> tuple[int, list[dict[str, Any]]]:
        evs = self.todos_los_eventos()
        recorte = evs[cursor:] if cursor < len(evs) else []
        return len(evs), recorte


_gestor_portero = GestorEventosPortero()


class ServidorPortero:
    def __init__(self, host: str = "0.0.0.0", puerto: int = 8080) -> None:
        self.host = host
        self.puerto = puerto
        self.httpd: ThreadingHTTPServer | None = None
        self.hilo: threading.Thread | None = None

    def iniciar(self) -> None:
        asegurar_jsonl_sincronizado()
        self.httpd = ThreadingHTTPServer((self.host, self.puerto), ManejadorPortero)
        self.hilo = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.hilo.start()

    def detener(self) -> None:
        _detener_hilo_mantenimiento()
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()


_sync_cache_lock = threading.Lock()
_sync_cache_clave: tuple[Any, ...] | None = None
_sync_cache_eventos: list[dict[str, Any]] = []


def asegurar_jsonl_sincronizado() -> list[dict[str, Any]]:
    """
    Lee portero_eventos.jsonl y garantiza sincronía bidireccional con SQLite
    para que tanto eventos de cámara como del Portero estén siempre unificados.
    """
    global _sync_cache_clave, _sync_cache_eventos
    ruta_jsonl = _gestor_portero.ruta_jsonl
    ruta_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if not ruta_jsonl.exists():
        ruta_jsonl.touch()

    with _sync_cache_lock:
        st = ruta_jsonl.stat()
        firma_db = repositorio.firma_eventos()
        clave_actual = (id(repositorio), str(ruta_jsonl), st.st_mtime_ns, st.st_size, *firma_db)
        if _sync_cache_clave == clave_actual:
            return list(_sync_cache_eventos)

        eventos_db = repositorio.listar_eventos(desde_seq=0, limite=5000)
        ids_db: set[str] = {ev["id"] for ev in eventos_db if "id" in ev}

        eventos_jsonl: list[dict[str, Any]] = []
        ids_jsonl: set[str] = set()

        with open(ruta_jsonl, "r", encoding="utf-8") as f:
            for linea in f:
                linea = linea.strip()
                if not linea:
                    continue
                try:
                    ev = json.loads(linea)
                    if validar_evento(ev) and ev["id"] not in ids_jsonl:
                        eventos_jsonl.append(ev)
                        ids_jsonl.add(ev["id"])
                        if ev["id"] not in ids_db:
                            repositorio.registrar_evento(ev)
                            ids_db.add(ev["id"])
                except Exception:
                    continue

        nuevos_para_jsonl = [ev for ev in eventos_db if ev["id"] not in ids_jsonl]

        if nuevos_para_jsonl:
            with open(ruta_jsonl, "a", encoding="utf-8") as f:
                for ev in nuevos_para_jsonl:
                    copia = {k: v for k, v in ev.items() if k != "seq"}
                    f.write(json.dumps(copia, ensure_ascii=False) + "\n")
                    eventos_jsonl.append(copia)
                f.flush()
                os.fsync(f.fileno())

        st_post = ruta_jsonl.stat()
        firma_post = repositorio.firma_eventos()
        _sync_cache_clave = (
            id(repositorio),
            str(ruta_jsonl),
            st_post.st_mtime_ns,
            st_post.st_size,
            *firma_post,
        )
        _sync_cache_eventos = list(eventos_jsonl)
        return list(eventos_jsonl)


class ManejadorPortero(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def _ip_cliente(self) -> str:
        try:
            return str(self.client_address[0])
        except Exception:
            return "127.0.0.1"

    def _enviar_cabeceras_cors(self) -> None:
        origen = self.headers.get("Origin")
        if origen:
            self.send_header("Access-Control-Allow-Origin", origen)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")
        else:
            self.send_header("Access-Control-Allow-Origin", "*")

    def _responder_json(
        self, codigo: int, payload: Any, *, cookies: list[str] | None = None
    ) -> None:
        cuerpo = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(cuerpo)))
        self.send_header("Cache-Control", "no-store")
        for ck in cookies or ():
            self.send_header("Set-Cookie", ck)
        self._enviar_cabeceras_cors()
        self.end_headers()
        self.wfile.write(cuerpo)

    def _responder_bytes(
        self,
        codigo: int,
        content_type: str,
        contenido: bytes,
        *,
        filename: str | None = None,
    ) -> None:
        self.send_response(codigo)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(contenido)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(contenido)

    def _es_cliente_local(self) -> bool:
        ip = str(self.client_address[0] if getattr(self, "client_address", None) else "").strip()
        return ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

    def _requerir_local(
        self,
        mensaje: str = "Esta operación solo está disponible en la computadora principal de puerta.",
    ) -> bool:
        if self._es_cliente_local():
            return True
        self._responder_json(403, {"ok": False, "error": mensaje})
        return False

    def _sesion_actual(self, *, refrescar: bool = False) -> dict[str, Any] | None:
        return gestor_sesiones.obtener_sesion(
            self.headers.get("Cookie"), refrescar_actividad=refrescar
        )

    def _requerir_sesion(self) -> dict[str, Any] | None:
        ses = self._sesion_actual(refrescar=True)
        if not ses:
            self._responder_json(401, {"ok": False, "error": "Sesión no iniciada o expirada."})
            return None
        return ses

    def _requerir_encargado(self) -> dict[str, Any] | None:
        ses = self._requerir_sesion()
        if not ses:
            return None
        if not ses.get("es_encargado"):
            self._responder_json(
                403, {"ok": False, "error": "Acceso restringido a Encargados / Docentes."}
            )
            return None
        return ses

    def _leer_body_json(self) -> Any:
        largo = int(self.headers.get("Content-Length", "0"))
        if largo <= 0:
            return {}
        crudo = self.rfile.read(largo).decode("utf-8")
        return json.loads(crudo) if crudo else {}

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._enviar_cabeceras_cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, X-Device-Token")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        ruta = parsed.path
        qs = parse_qs(parsed.query)

        if ruta in ("/", "/tablero"):
            if not RUTA_TABLERO.exists():
                self._responder_json(404, {"error": "No se encontró tablero/index.html"})
                return
            contenido = RUTA_TABLERO.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(contenido)))
            self.end_headers()
            self.wfile.write(contenido)
            return

        if ruta in ("/kiosco", "/kiosco/"):
            if not self._requerir_local("El modo kiosco solo funciona en la computadora principal."):
                return
            if not RUTA_KIOSCO.exists():
                self._responder_json(404, {"error": "No se encontró tablero/kiosco.html"})
                return
            contenido = RUTA_KIOSCO.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(contenido)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(contenido)
            return

        if ruta == "/health":
            eventos = asegurar_jsonl_sincronizado()
            self._responder_json(
                200,
                {
                    "hora": ahora_iso(),
                    "version": "2.0.0-lis",
                    "cantidad_eventos": len(eventos),
                    "reloj_confiable": True,
                },
            )
            return

        if ruta == "/events":
            cursor = int(qs.get("since", ["0"])[0])
            total_cursor, recorte = _gestor_portero.obtener_desde(cursor)
            self._responder_json(
                200,
                {
                    "eventos": recorte,
                    "events": recorte,
                    "proximo_cursor": total_cursor,
                    "cursor": total_cursor,
                    "total": total_cursor,
                },
            )
            return

        if ruta == "/auth/me":
            ses = self._sesion_actual(refrescar=False)
            self._responder_json(
                200,
                {
                    "ok": True,
                    "autenticado": bool(ses),
                    "usuario": ses,
                    "hay_encargados": repositorio.hay_encargados(),
                    "cliente_local": self._es_cliente_local(),
                },
            )
            return

        if ruta == "/state":
            eventos = asegurar_jsonl_sincronizado()
            estado = derivar_estado(eventos)
            rt = repositorio.leer_todos_estados_runtime()
            cfg_rec = rt.get(
                "config_reconocimiento",
                {
                    "resolucion": 112,
                    "resoluciones_disponibles": [112],
                    "modelo": "edgeface_s_gamma_05",
                    "motor": "edgeface_s",
                },
            )
            modelo_activo = str(cfg_rec.get("modelo", "edgeface_s_gamma_05"))
            tocar = str(qs.get("tocar", ["0"])[0]) == "1"
            ses = self._sesion_actual(refrescar=tocar)
            hay_enc = repositorio.hay_encargados()
            es_enc = bool(ses and ses.get("es_encargado"))
            es_local = self._es_cliente_local()

            estado["cliente_local"] = es_local
            estado["sesion"] = {
                "autenticado": bool(ses),
                "usuario": ses,
                "es_encargado": es_enc,
                "hay_encargados": hay_enc,
                "cliente_local": es_local,
            }
            estado["config_reconocimiento"] = cfg_rec

            if not es_local:
                estado["fichador"] = {}
                estado["enrolamiento"] = {"activo": False, "estado": "inactivo"}
                estado["camara_runtime"] = {
                    "activa": False,
                    "fps": 0.0,
                    "rostros_en_cuadro": 0,
                    "fuente": "0",
                    "resolucion": 112,
                }
                if es_enc:
                    estado["catalogo_inventario"] = repositorio.listar_inventario()
                    estado["perfiles"] = repositorio.listar_personas(modelo=modelo_activo)
                    estado["altas_pendientes"] = repositorio.listar_altas_pendientes()
                    estado["ultimos_eventos"] = list(reversed(eventos[-40:]))
                else:
                    estado["presentes"] = {}
                    estado["invitados_presentes"] = {}
                    estado["invitados_hoy"] = []
                    estado["prestamos"] = {}
                    estado["ultimos_eventos"] = []
                    estado["perfiles"] = []
                    estado["altas_pendientes"] = []
                    estado["total_eventos_validos"] = 0
                    estado["catalogo_inventario"] = []
            else:
                estado["catalogo_inventario"] = repositorio.listar_inventario()
                estado["fichador"] = rt.get("fichador_lcd", fichador.estado)
                estado["enrolamiento"] = rt.get(
                    "orden_enrolamiento", {"activo": False, "estado": "inactivo"}
                )
                estado["camara_runtime"] = rt.get(
                    "camara_estado", {"activa": False, "fps": 0.0, "rostros_en_cuadro": 0, "fuente": "0", "resolucion": 112}
                )
                estado["orden_camara"] = rt.get("orden_camara", {"fuente": "0", "capa_kinect": "puntos"})

                if es_enc or not hay_enc:
                    estado["perfiles"] = repositorio.listar_personas(modelo=modelo_activo)
                    estado["altas_pendientes"] = repositorio.listar_altas_pendientes()
                    estado["pruebas"] = rt.get("pruebas_estado", {})
                    estado["pruebas_config"] = rt.get("pruebas_config", {})
                    estado["ultimos_eventos"] = list(reversed(eventos[-40:]))
                else:
                    estado["perfiles"] = []
                    estado["total_perfiles"] = len(repositorio.listar_personas(modelo=modelo_activo))
                    estado["altas_pendientes"] = []
                    estado["ultimos_eventos"] = list(reversed([ev for ev in eventos if _es_evento_de_hoy(ev)][-30:]))

            self._responder_json(200, estado)
            return

        if ruta == "/api/mi-perfil":
            ses = self._requerir_sesion()
            if not ses:
                return
            dias_param = str(qs.get("dias", ["30"])[0]).strip().lower()
            dias = None if dias_param in ("", "todo", "all") else max(1, int(dias_param))
            eventos = asegurar_jsonl_sincronizado()
            cfg_rec = repositorio.leer_estado_runtime("config_reconocimiento", {})
            modelo_activo = str(cfg_rec.get("modelo", "edgeface_s_gamma_05"))
            perfil = repositorio.obtener_persona(ses["persona_id"], modelo=modelo_activo)
            stats = calcular_estadisticas_reales(
                eventos, [perfil] if perfil else [], filtro_persona_id=ses["nombre"], dias=dias
            )
            estado_der = derivar_estado(eventos)
            mis_eventos = [
                ev for ev in reversed(eventos)
                if str(ev.get("persona_id") or "").lower() in (ses["persona_id"].lower(), ses["nombre"].lower())
                or str((ev.get("meta") or {}).get("nombre") or "").lower() == ses["nombre"].lower()
            ][:40]
            mis_prestamos = [
                v for v in estado_der.get("prestamos", {}).values()
                if str(v.get("persona_id") or "").lower() in (ses["persona_id"].lower(), ses["nombre"].lower())
            ]
            self._responder_json(
                200,
                {
                    "ok": True,
                    "usuario": ses,
                    "perfil": perfil,
                    "estadisticas": stats,
                    "mis_eventos": mis_eventos,
                    "mis_prestamos": mis_prestamos,
                },
            )
            return

        if ruta in ("/api/estadisticas", "/api/estadisticas/exportar.csv"):
            ses = self._requerir_encargado()
            if not ses:
                return
            dias_param = str(qs.get("dias", ["30"])[0]).strip().lower()
            dias = None if dias_param in ("", "todo", "all") else max(1, int(dias_param))
            eventos = asegurar_jsonl_sincronizado()
            cfg_rec = repositorio.leer_estado_runtime("config_reconocimiento", {})
            modelo_activo = str(cfg_rec.get("modelo", "edgeface_s_gamma_05"))
            personas = repositorio.listar_personas(modelo=modelo_activo)
            stats = calcular_estadisticas_reales(eventos, personas, dias=dias)
            if ruta.endswith(".csv"):
                csv_bytes = exportar_estadisticas_csv(stats, eventos)
                self._responder_bytes(
                    200,
                    "text/csv; charset=utf-8",
                    csv_bytes,
                    filename="lis_estadisticas.csv",
                )
            else:
                self._responder_json(200, {"ok": True, "estadisticas": stats, "dias": dias})
            return

        if ruta == "/admin/altas_pendientes":
            ses = self._requerir_encargado()
            if not ses:
                return
            self._responder_json(200, {"ok": True, "pendientes": repositorio.listar_altas_pendientes()})
            return

        if ruta.startswith("/admin/altas_pendientes/") and ruta.endswith("/foto"):
            ses = self._requerir_encargado()
            if not ses:
                return
            partes = [p for p in ruta.split("/") if p]
            if len(partes) == 4:
                pid_foto = partes[2]
                ruta_jpg = repositorio.ruta_foto_pendiente(pid_foto)
                if ruta_jpg and ruta_jpg.exists():
                    self._responder_bytes(200, "image/jpeg", ruta_jpg.read_bytes())
                    return
            self.send_response(404)
            self.end_headers()
            return

        if ruta == "/telemetria/shadow":
            if repositorio.hay_encargados():
                ses = self._requerir_encargado()
                if not ses:
                    return
            limite = int(qs.get("limite", ["50"])[0])
            self._responder_json(
                200,
                {
                    "sqlite_vec_activo": repositorio.sqlite_vec_activo,
                    "registros": repositorio.listar_telemetria_shadow(limite=limite),
                },
            )
            return

        if ruta == "/pruebas/estado":
            st = repositorio.leer_estado_runtime("pruebas_estado", {})
            cfg = repositorio.leer_estado_runtime("pruebas_config", {})
            self._responder_json(200, {"estado": st, "config": cfg})
            return

        if ruta == "/pruebas/preview.jpg":
            jpg = obtener_preview_pruebas_jpeg()
            if jpg:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.end_headers()
                self.wfile.write(jpg)
            else:
                self.send_response(204)
                self.end_headers()
            return

        if ruta == "/frame.jpg":
            if not self._requerir_local("El flujo de cámara solo está disponible en la computadora principal."):
                return
            jpg = obtener_frame_jpeg()
            if jpg is None and RUTA_FRAME.exists():
                try:
                    jpg = RUTA_FRAME.read_bytes()
                except (PermissionError, OSError):
                    jpg = None
            if jpg:
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.end_headers()
                self.wfile.write(jpg)
            else:
                self.send_response(204)
                self.end_headers()
            return

        if ruta == "/video_feed":
            if not self._requerir_local("El flujo de cámara solo está disponible en la computadora principal."):
                return
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    jpg = obtener_frame_jpeg()
                    if jpg is None and RUTA_FRAME.exists():
                        try:
                            jpg = RUTA_FRAME.read_bytes()
                        except (PermissionError, OSError):
                            jpg = None
                    if jpg:
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                    time.sleep(0.08)
            except (BrokenPipeError, ConnectionResetError):
                return

        self._responder_json(404, {"error": f"Ruta no encontrada: {ruta}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        ruta = parsed.path

        if ruta == "/camara/frame_upload":
            if not self._requerir_local("Solo la computadora principal puede recibir cuadros de cámara."):
                return
            largo = int(self.headers.get("Content-Length", "0"))
            if largo > 0:
                datos_jpeg = self.rfile.read(largo)
                guardar_frame_subido_jpeg(datos_jpeg)
                ruta_subido = PROYECTO_DIR / "datos" / "frame_subido.jpg"
                guardar_frame_disco_seguro(datos_jpeg, ruta_subido)
                repositorio.guardar_estado_runtime("orden_camara", {"fuente": "navegador", "t": ahora_iso()})
                self._responder_json(200, {"ok": True})
            else:
                self._responder_json(400, {"error": "Cuerpo vacío"})
            return

        try:
            datos = self._leer_body_json()
        except Exception as exc:
            self._responder_json(400, {"error": f"JSON inválido: {exc}"})
            return

        if ruta == "/camara/configurar":
            if not self._requerir_local("La configuración de cámara solo está disponible en la computadora principal."):
                return
            orden_actual = repositorio.leer_estado_runtime(
                "orden_camara", {"fuente": "0", "capa_kinect": "puntos"}
            )
            fuente = (
                str(datos["fuente"]).strip()
                if "fuente" in datos
                else str(orden_actual.get("fuente", "0")).strip()
            )
            capa_kinect = (
                str(datos["capa_kinect"]).strip().lower()
                if "capa_kinect" in datos
                else str(orden_actual.get("capa_kinect", "puntos")).strip().lower()
            )
            if capa_kinect not in ("ninguna", "puntos", "profundidad"):
                self._responder_json(
                    400,
                    {"ok": False, "error": "Capa Kinect inválida. Use ninguna, puntos o profundidad."},
                )
                return
            repositorio.guardar_estado_runtime(
                "orden_camara",
                {"fuente": fuente, "capa_kinect": capa_kinect, "t": ahora_iso()},
            )
            self._responder_json(200, {"ok": True, "fuente": fuente, "capa_kinect": capa_kinect})
            return

        if ruta == "/reconocimiento/resolucion":
            if not self._requerir_local("La escala tensor solo se configura desde la computadora principal."):
                return
            resolucion = int(datos.get("resolucion", 160))
            if resolucion not in (112, 128, 160, 224):
                self._responder_json(400, {"ok": False, "error": "Resolución no soportada. Use 112, 128, 160 o 224."})
                return
            nueva_cfg = {
                "resolucion": resolucion,
                "resoluciones_disponibles": [112, 128, 160, 224],
                "t": ahora_iso(),
            }
            repositorio.guardar_estado_runtime("config_reconocimiento", nueva_cfg)
            self._responder_json(200, {"ok": True, "config": nueva_cfg})
            return

        if ruta == "/events":
            if not self._es_cliente_local():
                tok_cfg = str(leer_config_portero().get("token_dispositivo", "")).strip()
                tok_req = str(self.headers.get("X-Device-Token", "")).strip()
                if not (tok_cfg and tok_req == tok_cfg):
                    ses = self._requerir_encargado()
                    if not ses:
                        return
            lista = datos if isinstance(datos, list) else datos.get("events", [datos])
            eventos_actuales = asegurar_jsonl_sincronizado()
            ids_existentes = {e["id"] for e in eventos_actuales}
            aceptados: list[str] = []
            duplicados: list[str] = []

            for item in lista:
                if "id" not in item or "t" not in item:
                    ev = crear_evento(
                        tipo=item["tipo"],
                        origen=item.get("origen", "tablet-puerta"),
                        metodo=item.get("metodo", "manual"),
                        persona_id=item.get("persona_id"),
                        objeto_id=item.get("objeto_id"),
                        distancia=item.get("distancia"),
                        meta=item.get("meta") or {},
                    )
                else:
                    ev = item

                if not validar_evento(ev):
                    continue

                if ev["id"] in ids_existentes:
                    duplicados.append(ev["id"])
                    continue

                repositorio.registrar_evento(ev)
                ids_existentes.add(ev["id"])
                aceptados.append(ev["id"])

                if ev["tipo"] in ("entrada", "salida") and ev.get("persona_id"):
                    nombre_mostrar = (ev.get("meta") or {}).get("nombre") or ev["persona_id"]
                    fichador.notificar_evento_acceso(nombre_mostrar, ev["tipo"], ev.get("distancia"))

            asegurar_jsonl_sincronizado()
            self._responder_json(200, {"aceptados": aceptados, "duplicados": duplicados})
            return

        if ruta == "/auth/bootstrap":
            if repositorio.hay_encargados():
                self._responder_json(403, {"ok": False, "error": "Ya existe al menos un Encargado registrado."})
                return
            pin_admin_cfg = str(leer_config_portero().get("pin_admin", "1234"))
            pin_admin_req = str(datos.get("pin_admin", "")).strip()
            if pin_admin_req != pin_admin_cfg:
                self._responder_json(401, {"ok": False, "error": "Clave de bootstrap (pin_admin) incorrecta."})
                return
            nombre = str(datos.get("nombre", "")).strip()
            legajo = str(datos.get("legajo", "")).strip()
            pin = str(datos.get("pin", "")).strip()
            proyecto = str(datos.get("proyecto", "LIS")).strip() or "LIS"
            if not nombre or not legajo:
                self._responder_json(400, {"ok": False, "error": "Completá nombre y legajo."})
                return
            ok_fmt, err_fmt = validar_formato_pin(pin)
            if not ok_fmt:
                self._responder_json(400, {"ok": False, "error": err_fmt})
                return
            try:
                perfil = repositorio.crear_o_actualizar_persona(
                    nombre=nombre,
                    rol="Encargado",
                    proyecto=proyecto,
                    pin=pin,
                    consentimiento=True,
                    legajo=legajo,
                    pin_pendiente=False,
                    estado_alta="aprobada",
                )
            except ValueError as exc:
                self._responder_json(400, {"ok": False, "error": str(exc)})
                return
            token, ses = gestor_sesiones.crear_sesion(perfil)
            self._responder_json(
                200,
                {"ok": True, "usuario": ses, "perfil": perfil},
                cookies=[gestor_sesiones.cabecera_set_cookie(token)],
            )
            return

        if ruta == "/auth/check_legajo":
            legajo = str(datos.get("legajo", "")).strip()
            clave_rl = f"{self._ip_cliente()}:check"
            bloq, esp = gestor_sesiones.rate_limiter.esta_bloqueado(clave_rl)
            if bloq:
                self._responder_json(429, {"ok": False, "error": f"Demasiados intentos. Esperá {esp} s."})
                return
            perfil = repositorio.obtener_persona_por_legajo(legajo)
            if not perfil:
                gestor_sesiones.rate_limiter.registrar_fallo(clave_rl)
                self._responder_json(
                    200,
                    {"ok": True, "existe": False, "pin_pendiente": False, "requiere_codigo_reset": False},
                )
                return
            gestor_sesiones.rate_limiter.limpiar(clave_rl)
            self._responder_json(
                200,
                {
                    "ok": True,
                    "existe": True,
                    "nombre": perfil["nombre"],
                    "pin_pendiente": bool(perfil.get("pin_pendiente")),
                    "requiere_codigo_reset": bool(perfil.get("tiene_codigo_reset")),
                },
            )
            return

        if ruta == "/auth/login":
            legajo = str(datos.get("legajo", "")).strip()
            pin = str(datos.get("pin", "")).strip()
            clave_rl = f"{self._ip_cliente()}:login:{legajo}"
            bloq, esp = gestor_sesiones.rate_limiter.esta_bloqueado(clave_rl)
            if bloq:
                self._responder_json(429, {"ok": False, "error": f"Demasiados intentos fallidos. Esperá {esp} s."})
                return
            perfil_raw = repositorio.obtener_persona_por_legajo(legajo)
            if not perfil_raw:
                gestor_sesiones.rate_limiter.registrar_fallo(clave_rl)
                self._responder_json(401, {"ok": False, "error": "Legajo o PIN incorrecto."})
                return
            if perfil_raw.get("pin_pendiente"):
                self._responder_json(
                    409,
                    {
                        "ok": False,
                        "pin_pendiente": True,
                        "requiere_codigo_reset": bool(perfil_raw.get("tiene_codigo_reset")),
                        "error": "Tu cuenta requiere configurar un PIN nuevo antes de ingresar.",
                    },
                )
                return
            perfil = repositorio.verificar_pin(legajo, pin)
            if not perfil:
                gestor_sesiones.rate_limiter.registrar_fallo(clave_rl)
                self._responder_json(401, {"ok": False, "error": "Legajo o PIN incorrecto."})
                return
            gestor_sesiones.rate_limiter.limpiar(clave_rl)
            token, ses = gestor_sesiones.crear_sesion(perfil)
            self._responder_json(
                200,
                {"ok": True, "usuario": ses, "perfil": perfil},
                cookies=[gestor_sesiones.cabecera_set_cookie(token)],
            )
            return

        if ruta == "/auth/definir_pin":
            legajo = str(datos.get("legajo", "")).strip()
            nuevo_pin = str(datos.get("nuevo_pin", "")).strip()
            codigo_reset = str(datos.get("codigo_reset", "")).strip() or None
            clave_rl = f"{self._ip_cliente()}:definir:{legajo}"
            bloq, esp = gestor_sesiones.rate_limiter.esta_bloqueado(clave_rl)
            if bloq:
                self._responder_json(429, {"ok": False, "error": f"Demasiados intentos. Esperá {esp} s."})
                return
            perfil, err = repositorio.validar_codigo_reset(legajo, codigo_reset)
            if not perfil:
                gestor_sesiones.rate_limiter.registrar_fallo(clave_rl)
                self._responder_json(401, {"ok": False, "error": err or "No habilitado para definir PIN."})
                return
            ok_pin, msg_pin = repositorio.establecer_pin(perfil["id"], nuevo_pin)
            if not ok_pin:
                self._responder_json(400, {"ok": False, "error": msg_pin})
                return
            gestor_sesiones.rate_limiter.limpiar(clave_rl)
            perfil_actualizado = repositorio.obtener_persona(perfil["id"]) or perfil
            token, ses = gestor_sesiones.crear_sesion(perfil_actualizado)
            self._responder_json(
                200,
                {"ok": True, "usuario": ses, "perfil": perfil_actualizado, "mensaje": msg_pin},
                cookies=[gestor_sesiones.cabecera_set_cookie(token)],
            )
            return

        if ruta == "/auth/cambiar_pin":
            ses = self._requerir_sesion()
            if not ses:
                return
            pin_actual = str(datos.get("pin_actual", "")).strip()
            nuevo_pin = str(datos.get("nuevo_pin", "")).strip()
            if not repositorio.verificar_pin(ses["persona_id"], pin_actual):
                self._responder_json(401, {"ok": False, "error": "El PIN actual es incorrecto."})
                return
            ok_pin, msg_pin = repositorio.establecer_pin(ses["persona_id"], nuevo_pin)
            self._responder_json(200 if ok_pin else 400, {"ok": ok_pin, "mensaje": msg_pin, "error": None if ok_pin else msg_pin})
            return

        if ruta == "/auth/logout":
            gestor_sesiones.revocar_por_cookie(self.headers.get("Cookie"))
            self._responder_json(
                200,
                {"ok": True},
                cookies=[gestor_sesiones.cabecera_clear_cookie()],
            )
            return

        if ruta == "/admin/reset_pin":
            ses = self._requerir_encargado()
            if not ses:
                return
            objetivo = str(datos.get("persona_id") or datos.get("nombre") or datos.get("legajo") or "").strip()
            try:
                codigo = repositorio.generar_codigo_reset_pin(objetivo, minutos=15)
            except ValueError as exc:
                self._responder_json(404, {"ok": False, "error": str(exc)})
                return
            perfil_obj = repositorio.obtener_persona(objetivo)
            if perfil_obj:
                gestor_sesiones.revocar_por_persona(perfil_obj["id"])
            self._responder_json(
                200,
                {"ok": True, "codigo_temporal": codigo, "expira_minutos": 15},
            )
            return

        if ruta == "/admin/rol":
            ses = self._requerir_encargado()
            if not ses:
                return
            objetivo = str(datos.get("persona_id") or datos.get("nombre") or "").strip()
            nuevo_rol = str(datos.get("rol", "Integrante")).strip()
            perfil_act = repositorio.actualizar_rol_persona(objetivo, nuevo_rol)
            if not perfil_act:
                self._responder_json(404, {"ok": False, "error": "Perfil no encontrado."})
                return
            self._responder_json(200, {"ok": True, "perfil": perfil_act})
            return

        if ruta == "/admin/altas_pendientes/aprobar":
            ses = self._requerir_encargado()
            if not ses:
                return
            objetivo = str(datos.get("persona_id") or datos.get("nombre") or "").strip()
            ok = repositorio.aprobar_alta_pendiente(objetivo)
            self._responder_json(200 if ok else 404, {"ok": ok})
            return

        if ruta == "/admin/altas_pendientes/cancelar":
            ses = self._requerir_encargado()
            if not ses:
                return
            objetivo = str(datos.get("persona_id") or datos.get("nombre") or "").strip()
            perfil_obj = repositorio.obtener_persona(objetivo)
            ok = repositorio.cancelar_alta_pendiente(objetivo)
            if ok and perfil_obj:
                gestor_sesiones.revocar_por_persona(perfil_obj["id"])
            asegurar_jsonl_sincronizado()
            self._responder_json(200 if ok else 404, {"ok": ok})
            return

        if ruta == "/visitas/entrada":
            if not self._requerir_local("El ingreso de invitados solo se registra desde la computadora de puerta."):
                return
            nombre = str(datos.get("nombre", "")).strip()
            motivo = str(datos.get("motivo", "Estudiar")).strip() or "Estudiar"
            responsable = str(datos.get("responsable", "")).strip()
            if not nombre:
                self._responder_json(400, {"ok": False, "error": "Ingresá el nombre o legajo de la visita."})
                return
            visita_id = f"guest_{normalizar_slug(nombre)}_{uuid.uuid4().hex[:6]}"
            ev = crear_evento(
                tipo="visita_entrada",
                origen="tablet-puerta",
                metodo="guest",
                persona_id=visita_id,
                meta={"nombre": nombre, "motivo": motivo, "responsable": responsable, "visita_id": visita_id},
            )
            repositorio.registrar_evento(ev)
            asegurar_jsonl_sincronizado()
            self._responder_json(200, {"ok": True, "visita": ev})
            return

        if ruta == "/visitas/salida":
            if not self._es_cliente_local():
                ses = self._requerir_encargado()
                if not ses:
                    return
            visita_id = str(datos.get("visita_id", "")).strip()
            nombre = str(datos.get("nombre", "")).strip()
            if not visita_id:
                self._responder_json(400, {"ok": False, "error": "Falta visita_id para marcar salida."})
                return
            ev = crear_evento(
                tipo="visita_salida",
                origen="tablet-puerta",
                metodo="guest",
                persona_id=visita_id,
                meta={"nombre": nombre or visita_id, "visita_id": visita_id},
            )
            repositorio.registrar_evento(ev)
            asegurar_jsonl_sincronizado()
            self._responder_json(200, {"ok": True, "visita": ev})
            return

        if ruta == "/auth/pin":
            if not self._requerir_local("El fichado por PIN solo está permitido desde la computadora de puerta."):
                return
            usuario = str(datos.get("persona_id", "")).strip()
            pin = str(datos.get("pin", "")).strip()
            tipo_accion = datos.get("tipo", "entrada")
            origen = datos.get("origen", "tablet-puerta")
            metodo = datos.get("metodo", "pin")

            if usuario:
                perfil = repositorio.verificar_pin(usuario, pin)
                err_pin = "PIN incorrecto o usuario inexistente."
            else:
                perfil, err_pin = repositorio.buscar_por_pin(pin)
                err_pin = err_pin or "PIN incorrecto."

            if not perfil:
                fichador.notificar_evento_acceso("PIN INVALIDO", "error")
                self._responder_json(401, {"ok": False, "error": err_pin})
                return

            ev = crear_evento(
                tipo=tipo_accion,
                origen=origen,
                metodo=metodo,
                persona_id=perfil["nombre"],
                meta={"nombre": perfil["nombre"], "proyecto": perfil["proyecto"], "rol": perfil["rol"]},
            )
            repositorio.registrar_evento(ev)
            cam_rt = repositorio.leer_estado_runtime("camara_estado", {})
            repositorio.registrar_telemetria_shadow(
                modo="LIS",
                persona_id=perfil["nombre"],
                metodo=metodo,
                pistas_activas=int(cam_rt.get("rostros_en_cuadro", 0)),
                decision_shadow="pin_contingencia",
                meta={"origen": origen, "tipo_evento": tipo_accion},
            )
            asegurar_jsonl_sincronizado()
            fichador.notificar_evento_acceso(perfil["nombre"], tipo_accion, None)
            self._responder_json(200, {"ok": True, "evento": ev, "perfil": perfil})
            return

        if ruta in ("/perfiles", "/perfiles/alta_guiada"):
            if ruta == "/perfiles/alta_guiada":
                if not self._requerir_local("El alta biométrica guiada solo está disponible en la computadora de puerta."):
                    return
            elif not self._es_cliente_local():
                ses_chk = self._requerir_encargado()
                if not ses_chk:
                    return
            nombre = str(datos.get("nombre", "")).strip()
            legajo = str(datos.get("legajo", "")).strip() or None
            proyecto = str(datos.get("proyecto", "LIS")).strip() or "LIS"
            pin_pendiente = bool(datos.get("pin_pendiente", False))
            pin_bruto = datos.get("pin")
            pin = None if pin_pendiente else (str(pin_bruto).strip() if pin_bruto is not None else "1111")
            consentimiento = bool(datos.get("consentimiento", True))

            if not consentimiento:
                self._responder_json(
                    400,
                    {"ok": False, "error": "El consentimiento informado es obligatorio (Sección 13)."},
                )
                return
            if not nombre:
                self._responder_json(400, {"ok": False, "error": "Falta indicar el nombre del perfil."})
                return
            if not pin_pendiente and pin is not None and pin_bruto is not None:
                ok_fmt, err_fmt = validar_formato_pin(pin)
                if not ok_fmt:
                    self._responder_json(400, {"ok": False, "error": err_fmt})
                    return

            ses = self._sesion_actual(refrescar=True)
            hay_enc = repositorio.hay_encargados()
            es_encargado_o_sin_enc = bool((ses and ses.get("es_encargado")) or not hay_enc)
            existente = repositorio.obtener_persona(nombre) or (
                repositorio.obtener_persona_por_legajo(legajo) if legajo else None
            )
            if hay_enc and existente is not None:
                es_dueno = bool(ses and ses.get("persona_id") == existente["id"])
                if not (es_encargado_o_sin_enc or es_dueno):
                    self._responder_json(
                        403,
                        {"ok": False, "error": "Ese perfil ya existe. Iniciá sesión para actualizarlo o pedí a un Encargado."},
                    )
                    return

            rol = str(datos.get("rol", "Integrante")).strip() if es_encargado_o_sin_enc else (
                existente["rol"] if existente else "Integrante"
            )
            estado_alta = "aprobada" if es_encargado_o_sin_enc else (
                existente.get("estado_alta", "pendiente") if existente else "pendiente"
            )

            try:
                perfil = repositorio.crear_o_actualizar_persona(
                    nombre=nombre,
                    rol=rol,
                    proyecto=proyecto,
                    pin=pin,
                    consentimiento=consentimiento,
                    legajo=legajo,
                    pin_pendiente=pin_pendiente,
                    estado_alta=estado_alta,
                )
            except ValueError as exc:
                self._responder_json(400, {"ok": False, "error": str(exc)})
                return

            if ruta == "/perfiles":
                enrolar_ahora = bool(datos.get("enrolar_en_camara", False))
                orden = (
                    repositorio.solicitar_enrolamiento_camara(nombre=perfil["nombre"], muestras=5)
                    if enrolar_ahora
                    else None
                )
                self._responder_json(200, {"ok": True, "perfil": perfil, "orden_enrolamiento": orden})
                return

            poses = int(datos.get("poses", 5))
            modo = str(datos.get("modo", "normal")).strip()
            orden = repositorio.solicitar_enrolamiento_camara(
                nombre=perfil["nombre"],
                guiado=True,
                poses=poses,
                modo=modo,
            )
            fichador.cambiar_rgb(245, 158, 11)
            fichador.mostrar_mensaje("ALTA GUIADA", perfil["nombre"][:16])
            self._responder_json(200, {"ok": True, "perfil": perfil, "orden_enrolamiento": orden})
            return

        if ruta == "/pruebas/configurar":
            if not self._requerir_local():
                return
            cfg_actual = repositorio.leer_estado_runtime("pruebas_config", {})
            activo = bool(datos.get("activo", cfg_actual.get("activo", False)))
            sujeto = str(datos.get("sujeto", cfg_actual.get("sujeto", ""))).strip()
            usar_en_rec = bool(datos.get("usar_en_reconocimiento", cfg_actual.get("usar_en_reconocimiento", False)))
            reiniciar = bool(datos.get("reiniciar", False))
            ilum = datos.get("iluminacion") if "iluminacion" in datos else cfg_actual.get("iluminacion", {})
            resolucion = int(datos.get("resolucion", cfg_actual.get("resolucion", 160)))

            token = cfg_actual.get("token_reinicio", "")
            if reiniciar or not token:
                token = uuid.uuid4().hex[:8]
                repositorio.guardar_estado_runtime("pruebas_estado", {})

            nueva_cfg = {
                "activo": activo,
                "sujeto": sujeto,
                "usar_en_reconocimiento": usar_en_rec,
                "token_reinicio": token,
                "iluminacion": ilum,
                "resolucion": resolucion,
                "t": ahora_iso(),
            }
            repositorio.guardar_estado_runtime("pruebas_config", nueva_cfg)
            self._responder_json(200, {"ok": True, "config": nueva_cfg})
            return

        if ruta == "/perfiles/enrolar":
            if not self._requerir_local("El re-enrolamiento biométrico requiere estar en la computadora de puerta."):
                return
            nombre = str(datos.get("nombre", "")).strip()
            if not nombre:
                self._responder_json(400, {"ok": False, "error": "Falta indicar el nombre del perfil."})
                return
            perfil = repositorio.obtener_persona(nombre)
            ses = self._sesion_actual(refrescar=True)
            hay_enc = repositorio.hay_encargados()
            es_enc = bool(ses and ses.get("es_encargado"))
            if hay_enc and perfil is not None:
                es_dueno = bool(ses and ses.get("persona_id") == perfil["id"])
                if not (es_enc or es_dueno):
                    self._responder_json(
                        403,
                        {"ok": False, "error": "No tenés permiso para re-enrolar otro perfil."},
                    )
                    return
            if not perfil:
                perfil = repositorio.crear_o_actualizar_persona(
                    nombre=nombre,
                    rol="Integrante",
                    estado_alta="aprobada" if (es_enc or not hay_enc) else "pendiente",
                )
            guiado = bool(datos.get("guiado", False))
            poses = int(datos.get("poses", 5))
            modo = str(datos.get("modo", "normal"))
            orden = repositorio.solicitar_enrolamiento_camara(
                nombre=perfil["nombre"],
                muestras=poses if not guiado else 5,
                guiado=guiado,
                poses=poses,
                modo=modo,
            )
            fichador.cambiar_rgb(245, 158, 11)
            fichador.mostrar_mensaje("ALTA GUIADA" if guiado else "MODO ALTA CARA", perfil["nombre"][:16])
            self._responder_json(200, {"ok": True, "orden": orden})
            return

        if ruta == "/perfiles/eliminar":
            if repositorio.hay_encargados():
                ses = self._requerir_encargado()
                if not ses:
                    return
            nombre = str(datos.get("nombre", "")).strip()
            ok = repositorio.eliminar_persona(nombre)
            self._responder_json(200, {"ok": ok})
            return

        if ruta == "/perfiles/revertir_anclas":
            if repositorio.hay_encargados():
                ses = self._requerir_encargado()
                if not ses:
                    return
            objetivo = str(datos.get("persona_id") or datos.get("nombre") or "").strip() or None
            eliminados = repositorio.revertir_a_anclas(nombre_o_id=objetivo)
            self._responder_json(200, {"ok": True, "slots_eliminados": eliminados})
            return

        if ruta in ("/perfiles/cancelar_enrolamiento", "/perfiles/cancelar"):
            if not self._requerir_local():
                return
            repositorio.guardar_estado_runtime(
                "orden_enrolamiento",
                {
                    "activo": False,
                    "estado": "cancelado",
                    "mensaje": "Captura biométrica cancelada por el usuario.",
                    "t": ahora_iso(),
                },
            )
            fichador.cambiar_rgb(56, 189, 248)
            fichador.mostrar_mensaje("ENROLAMIENTO", "CANCELADO")
            self._responder_json(200, {"ok": True, "mensaje": "Captura biométrica cancelada exitosamente."})
            return

        if ruta == "/hardware/touch":
            if not self._requerir_local("El botón ACTIVAR solo opera en la computadora de puerta."):
                return
            repositorio.guardar_estado_runtime("touch_wake", {"activo": True, "t": ahora_iso()})
            self._responder_json(200, {"ok": True})
            return

        self._responder_json(404, {"error": f"Endpoint POST desconocido: {ruta}"})


def iniciar_servidor(puerto: int = 8080, host: str | None = None) -> ThreadingHTTPServer:
    asegurar_encargado_inicial()
    asegurar_jsonl_sincronizado()
    cfg = leer_config_portero()
    host_real = host or str(cfg.get("host_portero", "127.0.0.1"))
    servidor = ThreadingHTTPServer((host_real, puerto), ManejadorPortero)
    _iniciar_hilo_mantenimiento(cfg.get("intervalo_mantenimiento_segundos", 300))
    logging.info("Portero HTTP y Tablero escuchando en http://%s:%d/tablero", host_real, puerto)
    return servidor


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    srv = iniciar_servidor(8080)
    srv.serve_forever()
