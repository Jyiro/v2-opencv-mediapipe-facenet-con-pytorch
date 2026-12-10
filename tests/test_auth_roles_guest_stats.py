from __future__ import annotations

import http.cookiejar
import json
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from nucleo.auth import es_hash_scrypt, hash_pin, verificar_pin_hash
from nucleo.base_datos import RepositorioLIS
from nucleo.eventos import calcular_estadisticas_reales, crear_evento, derivar_estado, exportar_estadisticas_csv
from portero.servidor_portero import GestorEventosPortero, _detener_hilo_mantenimiento, iniciar_servidor


def _crear_opener() -> urllib.request.OpenerDirector:
    jar = http.cookiejar.CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def _post_json(opener: urllib.request.OpenerDirector, url: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener.open(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _get_json(opener: urllib.request.OpenerDirector, url: str) -> tuple[int, dict | bytes]:
    req = urllib.request.Request(url, method="GET")
    try:
        with opener.open(req, timeout=5) as resp:
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read()
            if "application/json" in ctype:
                return resp.status, json.loads(raw.decode("utf-8"))
            return resp.status, raw
    except urllib.error.HTTPError as err:
        raw = err.read()
        try:
            return err.code, json.loads(raw.decode("utf-8"))
        except Exception:
            return err.code, raw


@pytest.fixture
def servidor_aislado(tmp_path: Path):
    import portero.servidor_portero as sp

    repo_tmp = RepositorioLIS(
        ruta_db=tmp_path / "lis_test.db",
        ruta_caras_csv=tmp_path / "caras.csv",
        ruta_asistencia_csv=tmp_path / "asistencia.csv",
        ruta_ingresos_csv=tmp_path / "ingresos.csv",
    )
    gestor_tmp = GestorEventosPortero(ruta_jsonl=tmp_path / "portero.jsonl", repositorio_db=repo_tmp)

    repo_orig = sp.repositorio
    gestor_orig = sp._gestor_portero
    ses_orig = sp.gestor_sesiones
    sp.repositorio = repo_tmp
    sp._gestor_portero = gestor_tmp

    puerto = 8096
    srv = iniciar_servidor(puerto=puerto, host="127.0.0.1")
    hilo = threading.Thread(target=srv.serve_forever, daemon=True)
    hilo.start()
    try:
        yield f"http://127.0.0.1:{puerto}", repo_tmp, gestor_tmp
    finally:
        _detener_hilo_mantenimiento()
        srv.shutdown()
        srv.server_close()
        sp.repositorio = repo_orig
        sp._gestor_portero = gestor_orig
        sp.gestor_sesiones = ses_orig


def test_hash_scrypt_y_migracion_legacy(tmp_path: Path) -> None:
    h = hash_pin("4821")
    assert es_hash_scrypt(h)
    assert verificar_pin_hash("4821", h)
    assert not verificar_pin_hash("9999", h)

    # Crear DB legacy con columna pin en texto plano y verificar migración automática
    ruta_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(ruta_db))
    conn.executescript(
        """
        CREATE TABLE personas (
            id TEXT PRIMARY KEY,
            nombre TEXT UNIQUE NOT NULL,
            rol TEXT NOT NULL DEFAULT 'Integrante',
            proyecto TEXT NOT NULL DEFAULT 'LIS',
            pin TEXT NOT NULL DEFAULT '0000',
            consentimiento INTEGER NOT NULL DEFAULT 1,
            fecha_alta TEXT NOT NULL,
            activo INTEGER NOT NULL DEFAULT 1
        );
        INSERT INTO personas (id, nombre, rol, proyecto, pin, consentimiento, fecha_alta, activo)
        VALUES ('ana', 'Ana', 'Integrante', 'LIS', '4567', 1, '2026-10-01T00:00:00Z', 1);
        """
    )
    conn.commit()
    conn.close()

    repo = RepositorioLIS(
        ruta_db=ruta_db,
        ruta_caras_csv=tmp_path / "caras.csv",
        ruta_asistencia_csv=tmp_path / "asistencia.csv",
        ruta_ingresos_csv=tmp_path / "ingresos.csv",
    )
    lista = repo.listar_personas()
    assert len(lista) == 1
    assert "pin" not in lista[0] and "pin_hash" not in lista[0]
    assert lista[0]["tiene_pin"] is True
    assert repo.verificar_pin("Ana", "4567") is not None
    perfil_pin, err = repo.buscar_por_pin("4567")
    assert err is None and perfil_pin is not None and perfil_pin["nombre"] == "Ana"

    # Checkpoint WAL y backup rotativo atómico
    ck = repo.hacer_checkpoint_wal()
    assert ck["busy"] == 0
    bk1 = repo.crear_backup_rotativo(dir_backups=tmp_path / "bk", max_backups=2, forzar=True)
    time.sleep(0.02)
    bk2 = repo.crear_backup_rotativo(dir_backups=tmp_path / "bk", max_backups=2, forzar=True)
    assert bk1 is not None and bk2 is not None and len(list((tmp_path / "bk").glob("*.db"))) <= 2


def test_bootstrap_login_definir_cambiar_y_reset_pin_con_codigo(servidor_aislado) -> None:
    url, repo, _ = servidor_aislado
    op_enc = _crear_opener()
    op_alum = _crear_opener()

    # 1. Bootstrap del primer Encargado (rechaza pin_admin malo, acepta correcto)
    st, res = _post_json(
        op_enc,
        f"{url}/auth/bootstrap",
        {"pin_admin": "0000", "nombre": "Jonas", "legajo": "90001", "pin": "4821"},
    )
    assert st == 401
    st, res = _post_json(
        op_enc,
        f"{url}/auth/bootstrap",
        {"pin_admin": "1234", "nombre": "Jonas", "legajo": "90001", "pin": "4821"},
    )
    assert st == 200 and res["usuario"]["es_encargado"] is True

    # 2. Encargado da de alta a alumno con pin_pendiente=True
    st, res = _post_json(
        op_enc,
        f"{url}/perfiles",
        {"nombre": "Lucia", "legajo": "88123", "rol": "Integrante", "pin_pendiente": True, "consentimiento": True},
    )
    assert st == 200 and res["perfil"]["pin_pendiente"] is True

    # 3. Alumno consulta check_legajo -> pide definir PIN sin código temporal
    st, res = _post_json(op_alum, f"{url}/auth/check_legajo", {"legajo": "88123"})
    assert st == 200 and res["pin_pendiente"] is True and res["requiere_codigo_reset"] is False

    # Intento de colisión con el PIN del encargado (4821) falla
    st, res = _post_json(op_alum, f"{url}/auth/definir_pin", {"legajo": "88123", "nuevo_pin": "4821"})
    assert st == 400

    # Define su propio PIN (56789) -> abre sesión de Integrante
    st, res = _post_json(op_alum, f"{url}/auth/definir_pin", {"legajo": "88123", "nuevo_pin": "56789"})
    assert st == 200 and res["usuario"]["es_encargado"] is False

    # Cambiar PIN con validación de pin_actual
    st, _ = _post_json(op_alum, f"{url}/auth/cambiar_pin", {"pin_actual": "0000", "nuevo_pin": "2468"})
    assert st == 401
    st, res = _post_json(op_alum, f"{url}/auth/cambiar_pin", {"pin_actual": "56789", "nuevo_pin": "2468"})
    assert st == 200 and res["ok"] is True

    # 4. Encargado resetea PIN -> genera código temporal de 4 dígitos
    st, res = _post_json(op_enc, f"{url}/admin/reset_pin", {"legajo": "88123"})
    assert st == 200 and len(res["codigo_temporal"]) == 4
    codigo_tmp = res["codigo_temporal"]

    # Alumno verifica legajo -> requiere_codigo_reset True; código malo falla; código bueno habilita PIN nuevo
    st, res = _post_json(op_alum, f"{url}/auth/check_legajo", {"legajo": "88123"})
    assert st == 200 and res["pin_pendiente"] is True and res["requiere_codigo_reset"] is True

    st, _ = _post_json(
        op_alum,
        f"{url}/auth/definir_pin",
        {"legajo": "88123", "codigo_reset": "0000", "nuevo_pin": "7788"},
    )
    assert st == 401

    st, res = _post_json(
        op_alum,
        f"{url}/auth/definir_pin",
        {"legajo": "88123", "codigo_reset": codigo_tmp, "nuevo_pin": "7788"},
    )
    assert st == 200 and res["usuario"]["nombre"] == "Lucia"
    assert repo.verificar_pin("88123", "7788") is not None


def test_control_roles_puerta_solo_hoy_y_alta_pendiente(servidor_aislado) -> None:
    url, repo, gestor = servidor_aislado
    op_enc = _crear_opener()
    op_alum = _crear_opener()
    op_pub = _crear_opener()

    # Bootstrap encargado + crear alumno normal
    _post_json(op_enc, f"{url}/auth/bootstrap", {"pin_admin": "1234", "nombre": "Jonas", "legajo": "90001", "pin": "4821"})
    _post_json(op_enc, f"{url}/perfiles", {"nombre": "Mateo", "legajo": "77001", "rol": "Integrante", "pin": "3344", "consentimiento": True})

    # Registrar evento de día anterior para Jonas y de hoy para Mateo
    ev_ayer = crear_evento("entrada", persona_id="jonas", t="2020-01-10T10:00:00Z", meta={"nombre": "Jonas"})
    ev_hoy = crear_evento("entrada", persona_id="mateo", meta={"nombre": "Mateo"})
    gestor.registrar_eventos([ev_ayer, ev_hoy])

    # Puerta sin sesión solo ve eventos de hoy y NO ve perfiles ni altas pendientes
    st, state_pub = _get_json(op_pub, f"{url}/state")
    assert st == 200
    assert state_pub["perfiles"] == []
    ids_pub = {e["id"] for e in state_pub["ultimos_eventos"]}
    assert ev_hoy["id"] in ids_pub and ev_ayer["id"] not in ids_pub

    # Integrante autenticado solo ve sus datos en /api/mi-perfil y recibe 403 en /api/estadisticas y /admin/*
    st, _ = _post_json(op_alum, f"{url}/auth/login", {"legajo": "77001", "pin": "3344"})
    assert st == 200
    st, mi_perf = _get_json(op_alum, f"{url}/api/mi-perfil")
    assert st == 200 and len(mi_perf["mis_eventos"]) == 1 and mi_perf["mis_eventos"][0]["persona_id"] == "mateo"
    st_est, _ = _get_json(op_alum, f"{url}/api/estadisticas")
    assert st_est == 403
    st_csv, _ = _get_json(op_alum, f"{url}/api/estadisticas/exportar.csv")
    assert st_csv == 403

    # Auto-alta en puerta (incluso intentando rol="Encargado") fuerza rol="Integrante" y estado_alta="pendiente"
    st, res_auto = _post_json(
        op_pub,
        f"{url}/perfiles/alta_guiada",
        {"nombre": "Sofia Nueva", "legajo": "66001", "rol": "Encargado", "pin": "5566", "consentimiento": True},
    )
    assert st == 200
    assert res_auto["perfil"]["rol"] == "Integrante"
    assert res_auto["perfil"]["estado_alta"] == "pendiente"

    # Guardar foto temporal y probar acceso restringido + Aprobar borra foto / Cancelar borra perfil + eventos
    repo.registrar_foto_pendiente("sofia_nueva", b"\xff\xd8\xff\xe0MINIATURA")
    assert (repo.ruta_db.parent / "pendientes" / "sofia_nueva.jpg").exists()

    st_foto_alum, _ = _get_json(op_alum, f"{url}/admin/altas_pendientes/sofia_nueva/foto")
    assert st_foto_alum == 403
    st_foto_enc, jpg_enc = _get_json(op_enc, f"{url}/admin/altas_pendientes/sofia_nueva/foto")
    assert st_foto_enc == 200 and jpg_enc == b"\xff\xd8\xff\xe0MINIATURA"

    # Aprobar alta pendiente -> borra foto física pero mantiene perfil
    st_ap, _ = _post_json(op_enc, f"{url}/admin/altas_pendientes/aprobar", {"persona_id": "sofia_nueva"})
    assert st_ap == 200
    assert not (repo.ruta_db.parent / "pendientes" / "sofia_nueva.jpg").exists()
    assert repo.obtener_persona("sofia_nueva")["estado_alta"] == "aprobada"

    # Segunda alta pendiente cancelada -> borra foto, perfil y anula fichaje
    _post_json(op_pub, f"{url}/perfiles", {"nombre": "Intruso Test", "legajo": "66002", "pin": "6677", "consentimiento": True})
    repo.registrar_foto_pendiente("intruso_test", b"\xff\xd8\xff\xe0INTRUSO")
    _post_json(op_pub, f"{url}/auth/pin", {"pin": "6677", "tipo": "entrada"})
    st_can, _ = _post_json(op_enc, f"{url}/admin/altas_pendientes/cancelar", {"persona_id": "intruso_test"})
    assert st_can == 200
    assert not (repo.ruta_db.parent / "pendientes" / "intruso_test.jpg").exists()
    assert repo.obtener_persona("intruso_test") is None
    st, state_enc = _get_json(op_enc, f"{url}/state")
    assert "intruso_test" not in state_enc["presentes"]


def test_modo_guest_y_estadisticas_csv(servidor_aislado) -> None:
    url, repo, _ = servidor_aislado
    op_enc = _crear_opener()
    op_pub = _crear_opener()

    _post_json(op_enc, f"{url}/auth/bootstrap", {"pin_admin": "1234", "nombre": "Jonas", "legajo": "90001", "pin": "4821"})

    # Ingreso y salida Guest sin biometría
    st, v_in = _post_json(
        op_pub,
        f"{url}/visitas/entrada",
        {"nombre": "Visitante UTN", "motivo": "Usar PC", "responsable": "Jonas"},
    )
    assert st == 200
    visita_id = v_in["visita"]["persona_id"]

    st, st_pub = _get_json(op_pub, f"{url}/state")
    assert st == 200 and visita_id in st_pub["invitados_presentes"]
    assert visita_id not in st_pub["presentes"]

    st, _ = _post_json(op_pub, f"{url}/visitas/salida", {"visita_id": visita_id, "nombre": "Visitante UTN"})
    assert st == 200
    st, st_pub2 = _get_json(op_pub, f"{url}/state")
    assert visita_id not in st_pub2["invitados_presentes"]

    # Auto-cierre lógico de visita de día anterior
    ev_v_vieja = crear_evento(
        "visita_entrada",
        origen="tablet-puerta",
        metodo="guest",
        persona_id="guest_ayer",
        t="2020-02-01T14:00:00Z",
        meta={"nombre": "Ayer", "motivo": "Estudiar"},
    )
    ev_hoy_reg = crear_evento("entrada", persona_id="jonas", meta={"nombre": "Jonas"})
    est_hoy = derivar_estado([ev_v_vieja, ev_hoy_reg])
    assert "guest_ayer" not in est_hoy["invitados_presentes"]

    # Estadísticas reales y exportación CSV UTF-8 BOM
    evs = [
        crear_evento("entrada", persona_id="jonas", t="2026-12-09T10:00:00Z", meta={"nombre": "Jonas", "proyecto": "LIS"}),
        crear_evento("salida", persona_id="jonas", t="2026-12-09T12:30:00Z", meta={"nombre": "Jonas", "proyecto": "LIS"}),
        v_in["visita"],
    ]
    stats = calcular_estadisticas_reales(evs, repo.listar_personas())
    assert stats["totales"]["horas_totales"] == 2.5
    assert stats["visitas_guest"]["total"] == 1

    st_csv, raw_csv = _get_json(op_enc, f"{url}/api/estadisticas/exportar.csv")
    assert st_csv == 200 and isinstance(raw_csv, bytes)
    assert raw_csv.startswith(b"\xef\xbb\xbf")
    assert b"RESUMEN POR PERSONA" in raw_csv and b"LIBRO DE VISITAS" in raw_csv


def test_separacion_cliente_local_vs_remoto(servidor_aislado, monkeypatch) -> None:
    import portero.servidor_portero as sp

    url, _, gestor = servidor_aislado
    op_enc = _crear_opener()
    op_alum = _crear_opener()
    op_remoto_pub = _crear_opener()

    # Bootstrap Encargado y alta de Integrante desde local (antes de simular IP remota)
    st, _ = _post_json(
        op_enc,
        f"{url}/auth/bootstrap",
        {"pin_admin": "1234", "nombre": "Jonas", "legajo": "402334", "pin": "3172003"},
    )
    assert st == 200
    st, _ = _post_json(
        op_enc,
        f"{url}/perfiles",
        {"nombre": "Lucia", "legajo": "88123", "rol": "Integrante", "pin": "5588", "consentimiento": True},
    )
    assert st == 200
    ev = crear_evento("entrada", persona_id="lucia", meta={"nombre": "Lucia"})
    gestor.registrar_eventos([ev])

    # Login del alumno
    st, _ = _post_json(op_alum, f"{url}/auth/login", {"legajo": "88123", "pin": "5588"})
    assert st == 200

    # Simular que las peticiones llegan desde otra IP (celular / dispositivo externo)
    monkeypatch.setattr(sp.ManejadorPortero, "_es_cliente_local", lambda self: False)

    # 1. Remoto sin sesión: sin datos de sala ni controles de puerta/cámara
    st, st_pub = _get_json(op_remoto_pub, f"{url}/state")
    assert st == 200
    assert st_pub["cliente_local"] is False
    assert st_pub["presentes"] == {}
    assert st_pub["ultimos_eventos"] == []
    assert st_pub["perfiles"] == []

    for ruta_get in ("/video_feed", "/frame.jpg", "/kiosco"):
        st_g, _ = _get_json(op_remoto_pub, f"{url}{ruta_get}")
        assert st_g == 403

    for ruta_post, payload in (
        ("/hardware/touch", {}),
        ("/auth/pin", {"pin": "5588", "tipo": "entrada"}),
        ("/visitas/entrada", {"nombre": "Visita"}),
        ("/camara/configurar", {"fuente": "0"}),
    ):
        st_p, _ = _post_json(op_remoto_pub, f"{url}{ruta_post}", payload)
        assert st_p == 403, f"Esperaba 403 en {ruta_post}, obtuve {st_p}"

    st_perf_pub, _ = _post_json(
        op_remoto_pub, f"{url}/perfiles", {"nombre": "Otro", "legajo": "999", "pin": "1122"}
    )
    assert st_perf_pub in (401, 403)

    # 2. Remoto logueado como Integrante: ve su propio portal pero NO la sala ni controles de puerta
    st, st_alum = _get_json(op_alum, f"{url}/state")
    assert st == 200
    assert st_alum["presentes"] == {} and st_alum["perfiles"] == []
    st, mi_perf = _get_json(op_alum, f"{url}/api/mi-perfil")
    assert st == 200 and mi_perf["usuario"]["legajo"] == "88123"
    st_pin, _ = _post_json(op_alum, f"{url}/auth/pin", {"pin": "5588", "tipo": "entrada"})
    st_touch, _ = _post_json(op_alum, f"{url}/hardware/touch", {})
    st_perf_alum, _ = _post_json(
        op_alum, f"{url}/perfiles", {"nombre": "Otro", "legajo": "999", "pin": "1122"}
    )
    assert st_pin == 403 and st_touch == 403 and st_perf_alum == 403

    # 3. Remoto logueado como Encargado: accede a estadísticas, presentes, nómina y crear perfiles, sin puerta
    st, st_enc = _get_json(op_enc, f"{url}/state")
    assert st == 200
    assert "lucia" in st_enc["presentes"]
    assert len(st_enc["perfiles"]) == 2
    st_est, _ = _get_json(op_enc, f"{url}/api/estadisticas")
    assert st_est == 200
    st_alta_rem, _ = _post_json(
        op_enc,
        f"{url}/perfiles",
        {"nombre": "Docente Nuevo", "legajo": "70001", "rol": "Docente", "pin_pendiente": True, "consentimiento": True},
    )
    assert st_alta_rem == 200
    st_pin_enc, _ = _post_json(op_enc, f"{url}/auth/pin", {"pin": "3172003", "tipo": "entrada"})
    st_touch_enc, _ = _post_json(op_enc, f"{url}/hardware/touch", {})
    assert st_pin_enc == 403 and st_touch_enc == 403

