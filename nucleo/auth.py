from __future__ import annotations

import hashlib
import hmac
import secrets
import threading
import time
from http.cookies import SimpleCookie
from typing import Any

ROLES_ENCARGADO = frozenset({"docente", "encargado", "admin", "administrador"})
COOKIE_NOMBRE = "lis_sesion"
_SCRYPT_N = 16384
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32


def es_rol_encargado(rol: str | None) -> bool:
    """Devuelve True si el rol corresponde a Encargado o Docente."""
    return str(rol or "").strip().lower() in ROLES_ENCARGADO


def validar_formato_pin(pin: str) -> tuple[bool, str]:
    """Valida que un PIN nuevo tenga entre 4 y 8 dígitos numéricos."""
    limpio = str(pin or "").strip()
    if not limpio.isdigit():
        return False, "El PIN debe contener solo números."
    if not (4 <= len(limpio) <= 8):
        return False, "El PIN debe tener entre 4 y 8 dígitos."
    return True, ""


def hash_pin(pin: str) -> str:
    """Genera un hash scrypt con salt aleatorio para almacenar PIN o código temporal."""
    limpio = str(pin or "").strip()
    salt = secrets.token_bytes(16)
    derivado = hashlib.scrypt(
        limpio.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${salt.hex()}${derivado.hex()}"


def es_hash_scrypt(valor: str | None) -> bool:
    """Indica si el valor almacenado ya tiene formato scrypt$<salt>$<hash>."""
    return isinstance(valor, str) and valor.startswith("scrypt$") and valor.count("$") == 2


def verificar_pin_hash(pin: str, almacenado: str | None) -> bool:
    """Compara un PIN en texto plano contra un hash scrypt o valor legacy de forma constante."""
    limpio = str(pin or "").strip()
    if not limpio or not almacenado or almacenado == "***":
        return False
    if es_hash_scrypt(almacenado):
        try:
            _, salt_hex, hash_hex = almacenado.split("$", 2)
            salt = bytes.fromhex(salt_hex)
            esperado = bytes.fromhex(hash_hex)
            derivado = hashlib.scrypt(
                limpio.encode("utf-8"),
                salt=salt,
                n=_SCRYPT_N,
                r=_SCRYPT_R,
                p=_SCRYPT_P,
                dklen=len(esperado),
            )
            return hmac.compare_digest(derivado, esperado)
        except Exception:
            return False
    return hmac.compare_digest(limpio, str(almacenado).strip())


def generar_codigo_temporal() -> str:
    """Genera un código numérico aleatorio de 4 dígitos para reseteo asistido de PIN."""
    return f"{1000 + secrets.randbelow(9000)}"


class RateLimiter:
    """Limitador simple en memoria por IP/identificador (máx intentos en ventana móvil)."""

    def __init__(self, max_intentos: int = 5, ventana_seg: float = 60.0) -> None:
        self.max_intentos = max(1, int(max_intentos))
        self.ventana_seg = max(1.0, float(ventana_seg))
        self._lock = threading.Lock()
        self._intentos: dict[str, list[float]] = {}

    def _podar(self, clave: str, ahora: float) -> list[float]:
        limite = ahora - self.ventana_seg
        lista = [t for t in self._intentos.get(clave, []) if t > limite]
        if lista:
            self._intentos[clave] = lista
        else:
            self._intentos.pop(clave, None)
        return lista

    def esta_bloqueado(self, clave: str) -> tuple[bool, int]:
        ahora = time.monotonic()
        with self._lock:
            lista = self._podar(clave, ahora)
            if len(lista) >= self.max_intentos:
                espera = max(1, int(self.ventana_seg - (ahora - lista[0])))
                return True, espera
            return False, 0

    def registrar_fallo(self, clave: str) -> None:
        ahora = time.monotonic()
        with self._lock:
            lista = self._podar(clave, ahora)
            lista.append(ahora)
            self._intentos[clave] = lista

    def limpiar(self, clave: str) -> None:
        with self._lock:
            self._intentos.pop(clave, None)


class GestorSesiones:
    """Administra sesiones autenticadas mediante cookie HttpOnly y tokens HMAC-SHA256."""

    def __init__(self) -> None:
        self._clave_hmac = secrets.token_bytes(32)
        self._lock = threading.Lock()
        self._sesiones: dict[str, dict[str, Any]] = {}
        self.rate_limiter = RateLimiter(max_intentos=5, ventana_seg=60.0)

    def _firmar_token(self, token_id: str) -> str:
        firma = hmac.new(self._clave_hmac, token_id.encode("ascii"), hashlib.sha256).hexdigest()
        return f"{token_id}.{firma}"

    def _verificar_token(self, token_completo: str) -> str | None:
        if "." not in token_completo:
            return None
        token_id, firma = token_completo.split(".", 1)
        esperada = hmac.new(self._clave_hmac, token_id.encode("ascii"), hashlib.sha256).hexdigest()
        if hmac.compare_digest(firma, esperada):
            return token_id
        return None

    def crear_sesion(
        self,
        perfil: dict[str, Any],
        *,
        ttl_seg: int = 1800,
        ttl_inactividad_seg: int = 300,
    ) -> tuple[str, dict[str, Any]]:
        token_id = secrets.token_urlsafe(24)
        ahora = time.monotonic()
        sesion = {
            "persona_id": str(perfil.get("id", "")),
            "nombre": str(perfil.get("nombre", "")),
            "legajo": str(perfil.get("legajo") or ""),
            "rol": str(perfil.get("rol", "Integrante")),
            "proyecto": str(perfil.get("proyecto", "LIS")),
            "es_encargado": es_rol_encargado(perfil.get("rol")),
            "creado": ahora,
            "ultimo_uso": ahora,
            "ttl_seg": max(60, int(ttl_seg)),
            "ttl_inactividad_seg": max(30, int(ttl_inactividad_seg)),
        }
        token_firmado = self._firmar_token(token_id)
        with self._lock:
            self._sesiones[token_id] = sesion
        return token_firmado, dict(sesion)

    @staticmethod
    def extraer_token_cookie(cookie_header: str | None) -> str | None:
        if not cookie_header:
            return None
        c = SimpleCookie()
        try:
            c.load(cookie_header)
        except Exception:
            return None
        morsel = c.get(COOKIE_NOMBRE)
        return morsel.value if morsel else None

    def obtener_sesion(
        self,
        cookie_header: str | None,
        *,
        refrescar_actividad: bool = False,
    ) -> dict[str, Any] | None:
        token_completo = self.extraer_token_cookie(cookie_header)
        if not token_completo:
            return None
        token_id = self._verificar_token(token_completo)
        if not token_id:
            return None
        ahora = time.monotonic()
        with self._lock:
            sesion = self._sesiones.get(token_id)
            if not sesion:
                return None
            if (ahora - sesion["creado"]) > sesion["ttl_seg"]:
                self._sesiones.pop(token_id, None)
                return None
            if (ahora - sesion["ultimo_uso"]) > sesion["ttl_inactividad_seg"]:
                self._sesiones.pop(token_id, None)
                return None
            if refrescar_actividad:
                sesion["ultimo_uso"] = ahora
            return dict(sesion)

    def revocar_por_cookie(self, cookie_header: str | None) -> None:
        token_completo = self.extraer_token_cookie(cookie_header)
        if not token_completo:
            return
        token_id = self._verificar_token(token_completo)
        if token_id:
            with self._lock:
                self._sesiones.pop(token_id, None)

    def revocar_por_persona(self, persona_id: str) -> None:
        with self._lock:
            claves = [k for k, v in self._sesiones.items() if v.get("persona_id") == persona_id]
            for k in claves:
                self._sesiones.pop(k, None)

    @staticmethod
    def cabecera_set_cookie(token_firmado: str, max_age: int = 1800) -> str:
        return f"{COOKIE_NOMBRE}={token_firmado}; HttpOnly; SameSite=Lax; Path=/; Max-Age={int(max_age)}"

    @staticmethod
    def cabecera_clear_cookie() -> str:
        return f"{COOKIE_NOMBRE}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0"

