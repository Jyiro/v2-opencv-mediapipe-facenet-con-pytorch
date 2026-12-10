from __future__ import annotations
import csv
import io
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

TIPOS_VALIDOS = {
    "entrada",
    "salida",
    "visita_entrada",
    "visita_salida",
    "retiro",
    "devolucion",
    "aviso_creado",
    "aviso_cerrado",
    "estado_lab",
    "ambiente",
    "correccion",
}

ORIGENES_VALIDOS = {
    "pipeline-facial",
    "caja-fuerte",
    "tablet-puerta",
    "torre-estado",
    "armario",
}

METODOS_VALIDOS = {
    "cara+gesto",
    "qr",
    "pin",
    "pin_fisico",
    "manual",
    "sensor",
    "guest",
}


def ahora_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def crear_evento(
    tipo: str,
    origen: str = "pipeline-facial",
    metodo: str = "cara+gesto",
    persona_id: str | None = None,
    objeto_id: str | None = None,
    distancia: float | None = None,
    reloj_confiable: bool = True,
    meta: dict[str, Any] | None = None,
    evento_id: str | None = None,
    t: str | None = None,
) -> dict[str, Any]:
    if tipo not in TIPOS_VALIDOS:
        raise ValueError(f"Tipo de evento inválido: {tipo}")
    if origen not in ORIGENES_VALIDOS:
        raise ValueError(f"Origen inválido: {origen}")
    if metodo not in METODOS_VALIDOS:
        raise ValueError(f"Método inválido: {metodo}")

    evento = {
        "id": evento_id or str(uuid.uuid4()),
        "tipo": tipo,
        "persona_id": persona_id,
        "objeto_id": objeto_id,
        "t": t or ahora_iso(),
        "reloj_confiable": bool(reloj_confiable),
        "origen": origen,
        "metodo": metodo,
        "distancia": round(float(distancia), 4) if distancia is not None else None,
        "meta": meta or {},
    }
    return evento


def validar_evento(evento: dict[str, Any]) -> bool:
    campos_requeridos = {"id", "tipo", "t", "reloj_confiable", "origen", "metodo"}
    if not isinstance(evento, dict) or not campos_requeridos.issubset(evento.keys()):
        return False
    if evento["tipo"] not in TIPOS_VALIDOS:
        return False
    if evento["origen"] not in ORIGENES_VALIDOS:
        return False
    if evento["metodo"] not in METODOS_VALIDOS:
        return False
    return True


def _parse_iso(ts: str) -> datetime:
    try:
        if ts.endswith("Z"):
            ts = ts[:-1] + "+00:00"
        return datetime.fromisoformat(ts)
    except Exception:
        return datetime.now(timezone.utc)


class ListaAvisos(list):
    def __contains__(self, item: Any) -> bool:
        if super().__contains__(item):
            return True
        for x in self:
            if isinstance(x, dict) and (x.get("id") == item or x.get("objeto_id") == item):
                return True
        return False

    def __getitem__(self, key: Any) -> Any:
        if isinstance(key, str):
            for x in self:
                if isinstance(x, dict) and (x.get("id") == key or x.get("objeto_id") == key):
                    return x
        return super().__getitem__(key)


class EstadoLabDict(dict):
    def __eq__(self, other: Any) -> bool:
        if isinstance(other, str):
            return self.get("modo") == other
        return super().__eq__(other)


def derivar_estado(eventos: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Deriva el estado completo del laboratorio a partir de la secuencia inmutable de eventos.
    Respeta eventos de tipo 'correccion' que anulan o corrigen un evento previo por id.
    """
    ids_anulados: set[str] = set()
    for ev in eventos:
        if ev.get("tipo") == "correccion":
            corrige_id = (ev.get("meta") or {}).get("corrige_id")
            if corrige_id:
                ids_anulados.add(str(corrige_id))

    hoy_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    fecha_referencia = eventos[-1].get("t", "")[:10] if (eventos and eventos[-1].get("t")) else hoy_str
    estado_personas: dict[str, dict[str, Any]] = {}
    estado_invitados: dict[str, dict[str, Any]] = {}
    invitados_hoy: list[dict[str, Any]] = []
    prestamos: dict[str, dict[str, Any]] = {}
    avisos_map: dict[str, dict[str, Any]] = {}
    estado_lab = {
        "modo": "disponible",
        "abierto": True,
        "actualizado_t": None,
    }
    ambiente = {
        "temperatura": 22.5,
        "luz": 340,
        "lux": 340,
        "sonido": 38,
        "ruido": 38,
        "actualizado_t": None,
    }

    for ev in eventos:
        ev_id = ev.get("id")
        if not ev_id or ev_id in ids_anulados:
            continue

        tipo = ev.get("tipo")
        persona = ev.get("persona_id")
        objeto = ev.get("objeto_id")
        t_str = ev.get("t", "")
        meta = ev.get("meta") or {}

        if tipo in ("entrada", "salida") and persona:
            info = estado_personas.setdefault(
                persona,
                {
                    "persona_id": persona,
                    "nombre": meta.get("nombre", persona),
                    "dentro": False,
                    "ultima_entrada": None,
                    "ultima_salida": None,
                    "metodo": ev.get("metodo"),
                    "origen": ev.get("origen"),
                    "distancia": ev.get("distancia"),
                    "ingresos_hoy": 0,
                    "segundos_hoy": 0.0,
                    "_ts_entrada_abierta": None,
                },
            )
            if meta.get("nombre"):
                info["nombre"] = meta["nombre"]

            ts_actual = _parse_iso(t_str)
            es_hoy = (not t_str) or t_str.startswith(hoy_str) or t_str.startswith(fecha_referencia)

            if tipo == "entrada":
                info["dentro"] = True
                info["ultima_entrada"] = t_str
                info["metodo"] = ev.get("metodo")
                info["origen"] = ev.get("origen")
                info["distancia"] = ev.get("distancia")
                info["_ts_entrada_abierta"] = ts_actual
                if es_hoy:
                    info["ingresos_hoy"] += 1
            elif tipo == "salida":
                if info["dentro"] and info["_ts_entrada_abierta"] is not None:
                    delta = (ts_actual - info["_ts_entrada_abierta"]).total_seconds()
                    if delta > 0 and es_hoy:
                        info["segundos_hoy"] += delta
                info["dentro"] = False
                info["ultima_salida"] = t_str
                info["metodo"] = ev.get("metodo")
                info["origen"] = ev.get("origen")
                info["distancia"] = ev.get("distancia")
                info["_ts_entrada_abierta"] = None

        elif tipo in ("visita_entrada", "visita_salida") and (persona or meta.get("nombre")):
            visita_id = str(persona or meta.get("visita_id") or meta.get("nombre") or ev_id)
            nombre_inv = str(meta.get("nombre") or visita_id)
            fecha_ev = t_str[:10] if len(t_str) >= 10 else hoy_str
            es_hoy_vis = (not t_str) or fecha_ev == hoy_str or fecha_ev == fecha_referencia
            if tipo == "visita_entrada":
                registro_inv = {
                    "visita_id": visita_id,
                    "nombre": nombre_inv,
                    "motivo": str(meta.get("motivo") or "Estudiar"),
                    "responsable": str(meta.get("responsable") or ""),
                    "entrada": t_str,
                    "salida": None,
                    "fecha": fecha_ev,
                    "dentro": bool(es_hoy_vis),
                    "cierre_automatico": not es_hoy_vis,
                }
                estado_invitados[visita_id] = registro_inv
                if es_hoy_vis:
                    invitados_hoy.append(registro_inv)
            else:
                inv = estado_invitados.get(visita_id)
                if inv is not None:
                    inv["dentro"] = False
                    inv["salida"] = t_str
                    inv["cierre_automatico"] = False

        elif tipo == "retiro" and objeto and persona:
            prestamos[objeto] = {
                "objeto_id": objeto,
                "nombre_objeto": meta.get("nombre_objeto", objeto),
                "persona_id": persona,
                "desde": t_str,
                "metodo": ev.get("metodo"),
                "evento_id": ev_id,
            }
        elif tipo == "devolucion" and objeto:
            prestamos.pop(objeto, None)

        elif tipo == "aviso_creado":
            aviso_id = objeto or ev_id
            texto_aviso = meta.get("texto", "") or meta.get("titulo", "")
            avisos_map[aviso_id] = {
                "id": aviso_id,
                "autor": persona or "LIS",
                "texto": texto_aviso,
                "titulo": texto_aviso,
                "prioridad": meta.get("prioridad", "normal"),
                "vencimiento": meta.get("vencimiento", ""),
                "creado_t": t_str,
            }
        elif tipo == "aviso_cerrado":
            aviso_id = objeto or meta.get("aviso_id")
            if aviso_id:
                avisos_map.pop(str(aviso_id), None)

        elif tipo == "estado_lab":
            if "modo" in meta:
                estado_lab["modo"] = meta["modo"]
            if "abierto" in meta:
                estado_lab["abierto"] = bool(meta["abierto"])
            estado_lab["actualizado_t"] = t_str

        elif tipo == "ambiente":
            for k in ("temperatura", "luz", "sonido", "lux", "ruido"):
                if k in meta and meta[k] is not None:
                    ambiente[k] = meta[k]
                    if k == "luz":
                        ambiente["lux"] = meta[k]
                    elif k == "lux":
                        ambiente["luz"] = meta[k]
                    elif k == "sonido":
                        ambiente["ruido"] = meta[k]
                    elif k == "ruido":
                        ambiente["sonido"] = meta[k]
            ambiente["actualizado_t"] = t_str

    ahora_dt = datetime.now(timezone.utc)
    presentes: dict[str, dict[str, Any]] = {}
    resumen_personas: dict[str, dict[str, Any]] = {}

    for pid, pdata in estado_personas.items():
        segundos_totales = pdata["segundos_hoy"]
        if pdata["dentro"] and pdata["_ts_entrada_abierta"] is not None:
            delta_vivo = max(0.0, (ahora_dt - pdata["_ts_entrada_abierta"]).total_seconds())
            segundos_totales += delta_vivo

        limpio = {
            "persona_id": pid,
            "nombre": pdata["nombre"],
            "dentro": pdata["dentro"],
            "ultima_entrada": pdata["ultima_entrada"],
            "ultima_salida": pdata["ultima_salida"],
            "metodo": pdata["metodo"],
            "origen": pdata["origen"],
            "distancia": pdata["distancia"],
            "ingresos_hoy": pdata["ingresos_hoy"],
            "reingresos_hoy": pdata["ingresos_hoy"],
            "minutos_hoy": round(segundos_totales / 60.0, 1),
        }
        resumen_personas[pid] = limpio
        if pdata["dentro"]:
            presentes[pid] = limpio

    invitados_presentes: dict[str, dict[str, Any]] = {
        vid: dict(v) for vid, v in estado_invitados.items() if v.get("dentro")
    }

    return {
        "presentes": presentes,
        "personas_actividad": resumen_personas,
        "invitados_presentes": invitados_presentes,
        "invitados_hoy": [dict(v) for v in invitados_hoy],
        "prestamos": prestamos,
        "avisos": ListaAvisos(avisos_map.values()),
        "estado_lab": EstadoLabDict(estado_lab),
        "ambiente": ambiente,
        "total_eventos_validos": len(eventos) - len(ids_anulados),
    }


def _identificador_coincide(ev: dict[str, Any], filtro_persona_id: str | None) -> bool:
    if not filtro_persona_id:
        return True
    alvo = str(filtro_persona_id).strip().lower()
    pid = str(ev.get("persona_id") or "").strip().lower()
    nom = str((ev.get("meta") or {}).get("nombre") or "").strip().lower()
    return pid == alvo or nom == alvo


def calcular_estadisticas_reales(
    eventos: list[dict[str, Any]],
    personas: list[dict[str, Any]] | None = None,
    *,
    filtro_persona_id: str | None = None,
    dias: int | None = None,
) -> dict[str, Any]:
    """Calcula horas, sesiones, ocupación horaria, métodos y visitas Guest reales desde eventos."""
    ids_anulados: set[str] = set()
    for ev in eventos:
        if ev.get("tipo") == "correccion":
            corrige_id = (ev.get("meta") or {}).get("corrige_id")
            if corrige_id:
                ids_anulados.add(str(corrige_id))

    ahora_dt = datetime.now(timezone.utc)
    limite_dt = (ahora_dt - timedelta(days=int(dias))) if dias else None

    personas_map: dict[str, dict[str, Any]] = {}
    for p in personas or []:
        pid = str(p.get("id") or "").strip().lower()
        nom = str(p.get("nombre") or "").strip().lower()
        if pid:
            personas_map[pid] = p
        if nom:
            personas_map[nom] = p

    acum_persona: dict[str, dict[str, Any]] = {}
    abiertas: dict[str, datetime] = {}
    horas_por_dia: dict[str, float] = {}
    ocupacion_horaria: dict[int, int] = {h: 0 for h in range(24)}
    metodos: dict[str, int] = {}
    proyectos: dict[str, float] = {}
    visitas_lista: list[dict[str, Any]] = []
    visitas_abiertas: dict[str, dict[str, Any]] = {}
    motivos_guest: dict[str, int] = {}
    total_ingresos = 0

    for ev in eventos:
        ev_id = ev.get("id")
        if not ev_id or ev_id in ids_anulados:
            continue
        tipo = ev.get("tipo")
        t_str = str(ev.get("t") or "")
        ts = _parse_iso(t_str) if t_str else ahora_dt
        if limite_dt and ts < limite_dt:
            continue
        meta = ev.get("meta") or {}

        if tipo in ("visita_entrada", "visita_salida"):
            if filtro_persona_id:
                continue
            vid = str(ev.get("persona_id") or meta.get("visita_id") or meta.get("nombre") or ev_id)
            if tipo == "visita_entrada":
                motivo = str(meta.get("motivo") or "Estudiar")
                motivos_guest[motivo] = motivos_guest.get(motivo, 0) + 1
                item_vis = {
                    "visita_id": vid,
                    "nombre": str(meta.get("nombre") or vid),
                    "motivo": motivo,
                    "responsable": str(meta.get("responsable") or ""),
                    "entrada": t_str,
                    "salida": None,
                    "minutos": 0.0,
                    "_ts": ts,
                }
                visitas_lista.append(item_vis)
                visitas_abiertas[vid] = item_vis
            else:
                item_vis = visitas_abiertas.pop(vid, None)
                if item_vis is not None:
                    item_vis["salida"] = t_str
                    mins = max(0.0, (ts - item_vis["_ts"]).total_seconds() / 60.0)
                    item_vis["minutos"] = round(mins, 1)
            continue

        if tipo not in ("entrada", "salida"):
            continue
        if not _identificador_coincide(ev, filtro_persona_id):
            continue

        pid_raw = str(ev.get("persona_id") or meta.get("nombre") or "")
        if not pid_raw:
            continue
        clave = pid_raw.strip().lower()
        perfil_ref = personas_map.get(clave) or personas_map.get(str(meta.get("nombre") or "").strip().lower()) or {}

        reg = acum_persona.setdefault(
            clave,
            {
                "persona_id": perfil_ref.get("id") or pid_raw,
                "nombre": perfil_ref.get("nombre") or meta.get("nombre") or pid_raw,
                "legajo": perfil_ref.get("legajo") or "",
                "rol": perfil_ref.get("rol") or meta.get("rol") or "Integrante",
                "proyecto": perfil_ref.get("proyecto") or meta.get("proyecto") or "LIS",
                "sesiones": 0,
                "horas_totales": 0.0,
                "ultimo_ingreso": None,
                "metodos": {},
            },
        )
        metodo = str(ev.get("metodo") or "manual")
        dia_str = t_str[:10] if len(t_str) >= 10 else ahora_dt.strftime("%Y-%m-%d")

        if tipo == "entrada":
            total_ingresos += 1
            reg["sesiones"] += 1
            reg["ultimo_ingreso"] = t_str
            reg["metodos"][metodo] = reg["metodos"].get(metodo, 0) + 1
            metodos[metodo] = metodos.get(metodo, 0) + 1
            ocupacion_horaria[ts.astimezone().hour] += 1
            abiertas[clave] = ts
        elif tipo == "salida":
            ts_in = abiertas.pop(clave, None)
            if ts_in is not None:
                horas = max(0.0, (ts - ts_in).total_seconds() / 3600.0)
                reg["horas_totales"] += horas
                dia_in = ts_in.strftime("%Y-%m-%d")
                horas_por_dia[dia_in] = horas_por_dia.get(dia_in, 0.0) + horas
                proy = str(reg["proyecto"] or "LIS")
                proyectos[proy] = proyectos.get(proy, 0.0) + horas

    # Si hay sesiones abiertas de hoy, sumar tiempo en curso (si son de días pasados, no inflar horas)
    hoy_str = ahora_dt.strftime("%Y-%m-%d")
    for clave, ts_in in abiertas.items():
        if ts_in.strftime("%Y-%m-%d") == hoy_str:
            horas = max(0.0, (ahora_dt - ts_in).total_seconds() / 3600.0)
            reg = acum_persona[clave]
            reg["horas_totales"] += horas
            horas_por_dia[hoy_str] = horas_por_dia.get(hoy_str, 0.0) + horas
            proy = str(reg["proyecto"] or "LIS")
            proyectos[proy] = proyectos.get(proy, 0.0) + horas

    resumen_personas = []
    horas_totales_globales = 0.0
    for item in acum_persona.values():
        h_red = round(item["horas_totales"], 2)
        horas_totales_globales += h_red
        copia = dict(item)
        copia["horas_totales"] = h_red
        resumen_personas.append(copia)
    resumen_personas.sort(key=lambda r: (-r["horas_totales"], r["nombre"]))

    visitas_limpias = []
    minutos_guest_total = 0.0
    for v in visitas_lista:
        minutos_guest_total += float(v.get("minutos") or 0.0)
        visitas_limpias.append({k: val for k, val in v.items() if k != "_ts"})

    dias_ordenados = [
        {"fecha": k, "horas": round(v, 2)} for k, v in sorted(horas_por_dia.items())[-14:]
    ]

    return {
        "totales": {
            "horas_totales": round(horas_totales_globales, 2),
            "ingresos_totales": total_ingresos,
            "personas_activas": len(resumen_personas),
            "visitas_guest": len(visitas_limpias),
            "minutos_guest": round(minutos_guest_total, 1),
        },
        "resumen_personas": resumen_personas,
        "horas_por_dia": dias_ordenados,
        "ocupacion_horaria": [{"hora": h, "ingresos": ocupacion_horaria[h]} for h in range(24)],
        "distribucion_metodos": metodos,
        "horas_por_proyecto": {k: round(v, 2) for k, v in proyectos.items()},
        "visitas_guest": {
            "total": len(visitas_limpias),
            "por_motivo": motivos_guest,
            "registros": list(reversed(visitas_limpias[-50:])),
        },
    }


def exportar_estadisticas_csv(estadisticas: dict[str, Any], eventos: list[dict[str, Any]]) -> bytes:
    """Exporta estadísticas y eventos a CSV con BOM UTF-8 y ';' listo para Excel/LibreOffice."""
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")

    w.writerow(["RESUMEN POR PERSONA (LIS - UTN FRC)"])
    w.writerow(["Nombre", "Legajo", "Rol", "Proyecto", "Sesiones", "Horas Totales", "Ultimo Ingreso"])
    for r in estadisticas.get("resumen_personas", []):
        w.writerow([
            r.get("nombre", ""),
            r.get("legajo", ""),
            r.get("rol", ""),
            r.get("proyecto", ""),
            r.get("sesiones", 0),
            str(r.get("horas_totales", 0.0)).replace(".", ","),
            r.get("ultimo_ingreso") or "",
        ])

    w.writerow([])
    w.writerow(["DETALLE DE INGRESOS Y EGRESOS"])
    w.writerow(["Fecha/Hora UTC", "Tipo", "Persona", "Metodo", "Origen", "Proyecto"])
    for ev in eventos:
        if ev.get("tipo") in ("entrada", "salida"):
            meta = ev.get("meta") or {}
            w.writerow([
                ev.get("t", ""),
                ev.get("tipo", ""),
                meta.get("nombre") or ev.get("persona_id") or "",
                ev.get("metodo", ""),
                ev.get("origen", ""),
                meta.get("proyecto", "LIS"),
            ])

    visitas = estadisticas.get("visitas_guest", {}).get("registros", [])
    if visitas:
        w.writerow([])
        w.writerow(["LIBRO DE VISITAS (MODO GUEST)"])
        w.writerow(["Nombre", "Motivo", "Responsable", "Entrada", "Salida", "Minutos"])
        for v in visitas:
            w.writerow([
                v.get("nombre", ""),
                v.get("motivo", ""),
                v.get("responsable", ""),
                v.get("entrada", ""),
                v.get("salida") or "",
                str(v.get("minutos", 0.0)).replace(".", ","),
            ])

    return ("\ufeff" + buf.getvalue()).encode("utf-8")
