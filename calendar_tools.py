"""Herramientas de agenda y calendario (Local CSV + Google Calendar API).

Permite agendar exámenes, entregas, citas y recordatorios reutilizando las
mismas credenciales de cuenta de servicio (``credentials.json`` o
``GOOGLE_SERVICE_ACCOUNT_JSON``) que usa Google Sheets.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import date, datetime, timedelta
from pathlib import Path
import time
from typing import Any, Protocol
from urllib.parse import quote

from tools import ToolSpec

AGENDA_HEADERS = [
    "id",
    "fecha",
    "hora",
    "duracion_minutos",
    "titulo",
    "categoria",
    "descripcion",
]
DEFAULT_AGENDA_PATH = Path(__file__).resolve().parent / "agenda.csv"
DEFAULT_CREDENTIALS_PATH = Path(__file__).resolve().parent / "credentials.json"
DEFAULT_TIMEZONE = "America/Lima"
# Mínimo privilegio: solo leer/crear/editar eventos, sin administrar permisos del calendario.
CALENDAR_SCOPES = ("https://www.googleapis.com/auth/calendar.events",)
CALENDAR_API_BASE = "https://www.googleapis.com/calendar/v3/calendars"


class CalendarStorage(Protocol):
    """Contrato común para repositorios de agenda (CSV local o Google Calendar)."""

    def add_event(
        self,
        titulo: str,
        fecha: str,
        hora: str | None = None,
        duracion_minutos: int = 60,
        categoria: str = "General",
        descripcion: str = "",
    ) -> dict[str, Any]: ...

    def list_events(
        self,
        fecha_desde: str | None = None,
        limite: int = 10,
    ) -> list[dict[str, Any]]: ...

    def delete_event(self, event_id: str | None = None) -> dict[str, Any] | None: ...


def _normalize_date(raw_date: str) -> str:
    cleaned = raw_date.strip()
    datetime.strptime(cleaned, "%Y-%m-%d")
    return cleaned


def _normalize_time(raw_time: str | None) -> str:
    if not raw_time or not str(raw_time).strip():
        return ""
    cleaned = str(raw_time).strip()
    parsed = datetime.strptime(cleaned, "%H:%M")
    return parsed.strftime("%H:%M")


class LocalCalendarRepository:
    """Repositorio CSV local para simular Google Calendar sin conexión."""

    def __init__(self, csv_path: Path = DEFAULT_AGENDA_PATH) -> None:
        self.csv_path = Path(csv_path)
        self._ensure_file()

    def _ensure_file(self) -> None:
        if not self.csv_path.exists():
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=AGENDA_HEADERS)
                writer.writeheader()

    def read_all(self) -> list[dict[str, str]]:
        self._ensure_file()
        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def write_all(self, rows: list[dict[str, Any]]) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=AGENDA_HEADERS)
            writer.writeheader()
            writer.writerows(rows)

    def add_event(
        self,
        titulo: str,
        fecha: str,
        hora: str | None = None,
        duracion_minutos: int = 60,
        categoria: str = "General",
        descripcion: str = "",
    ) -> dict[str, Any]:
        clean_title = titulo.strip()
        if not clean_title:
            raise ValueError("El título del evento no puede estar vacío.")

        norm_date = _normalize_date(fecha)
        norm_time = _normalize_time(hora)
        duration = max(15, int(duracion_minutos or 60))

        rows = self.read_all()
        next_id = max(
            (int(r["id"]) for r in rows if str(r.get("id", "")).isdigit()),
            default=0,
        ) + 1
        event = {
            "id": str(next_id),
            "fecha": norm_date,
            "hora": norm_time,
            "duracion_minutos": str(duration),
            "titulo": clean_title,
            "categoria": categoria.strip() or "General",
            "descripcion": descripcion.strip(),
        }
        rows.append(event)
        self.write_all(rows)
        return event

    def list_events(
        self,
        fecha_desde: str | None = None,
        limite: int = 10,
    ) -> list[dict[str, Any]]:
        rows = self.read_all()
        min_date = (fecha_desde or date.today().isoformat()).strip()
        filtered = [r for r in rows if str(r.get("fecha", "")) >= min_date]
        filtered.sort(key=lambda r: (r.get("fecha", ""), r.get("hora", "") or "00:00"))
        return filtered[: max(1, int(limite))]

    def delete_event(self, event_id: str | None = None) -> dict[str, Any] | None:
        rows = self.read_all()
        if not rows:
            return None

        if event_id:
            target = str(event_id).strip()
            for idx in range(len(rows) - 1, -1, -1):
                if str(rows[idx].get("id")) == target:
                    removed = rows.pop(idx)
                    self.write_all(rows)
                    return removed
            return None

        removed = rows.pop()
        self.write_all(rows)
        return removed


class GoogleCalendarRepository:
    """Repositorio conectado a Google Calendar API v3."""

    def __init__(
        self,
        calendar_id: str | None = None,
        timezone: str | None = None,
        credentials_file: str | Path | None = None,
        credentials_json: str | None = None,
        session: Any | None = None,
        cache_ttl_seconds: float = 45.0,
    ) -> None:
        self.calendar_id = (
            calendar_id or os.getenv("GOOGLE_CALENDAR_ID", "").strip()
        )
        self.timezone = timezone or os.getenv("GOOGLE_TIMEZONE", DEFAULT_TIMEZONE)
        self.credentials_file = credentials_file
        self.credentials_json = credentials_json or os.getenv(
            "GOOGLE_SERVICE_ACCOUNT_JSON"
        )
        self._session = session
        self._last_created_id: str | None = None
        self.cache_ttl_seconds = max(0.0, float(cache_ttl_seconds))
        self._events_cache: dict[tuple[str, int], tuple[float, list[dict[str, Any]]]] = {}

    def _get_session(self) -> Any:
        if self._session is not None:
            return self._session

        from google.auth.transport.requests import AuthorizedSession
        from google.oauth2.service_account import Credentials

        if self.credentials_json:
            info = json.loads(self.credentials_json)
            creds = Credentials.from_service_account_info(info, scopes=CALENDAR_SCOPES)
        else:
            candidate = (
                self.credentials_file
                or os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE")
                or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
            )
            path = Path(candidate) if candidate else DEFAULT_CREDENTIALS_PATH
            if not path.exists():
                raise RuntimeError(
                    "No se encontraron credenciales de Google para Calendar."
                )
            creds = Credentials.from_service_account_file(
                str(path), scopes=CALENDAR_SCOPES
            )

        self._session = AuthorizedSession(creds)
        return self._session

    def _events_url(self, suffix: str = "") -> str:
        if not self.calendar_id:
            raise RuntimeError(
                "Falta configurar GOOGLE_CALENDAR_ID (normalmente tu correo de Gmail "
                "o el ID del calendario compartido con la cuenta de servicio)."
            )
        encoded = quote(self.calendar_id, safe="")
        return f"{CALENDAR_API_BASE}/{encoded}/events{suffix}"

    def _map_api_item(self, item: dict[str, Any]) -> dict[str, Any]:
        start_info = item.get("start") or {}
        if "dateTime" in start_info:
            dt_str = str(start_info["dateTime"])
            fecha = dt_str[:10]
            hora = dt_str[11:16]
        else:
            fecha = str(start_info.get("date", ""))
            hora = ""

        summary = str(item.get("summary", "Evento"))
        categoria = "Examen" if "examen" in summary.lower() else "General"
        return {
            "id": str(item.get("id", "")),
            "fecha": fecha,
            "hora": hora,
            "titulo": summary,
            "categoria": categoria,
            "descripcion": str(item.get("description", "")),
            "htmlLink": str(item.get("htmlLink", "")),
        }

    def add_event(
        self,
        titulo: str,
        fecha: str,
        hora: str | None = None,
        duracion_minutos: int = 60,
        categoria: str = "General",
        descripcion: str = "",
    ) -> dict[str, Any]:
        clean_title = titulo.strip()
        if not clean_title:
            raise ValueError("El título del evento no puede estar vacío.")

        norm_date = _normalize_date(fecha)
        norm_time = _normalize_time(hora)
        duration = max(15, int(duracion_minutos or 60))

        body: dict[str, Any] = {
            "summary": clean_title,
            "description": (
                f"[{categoria}] {descripcion}".strip()
                if categoria and categoria != "General"
                else descripcion.strip()
            ),
            "reminders": {
                "useDefault": False,
                "overrides": [
                    {"method": "popup", "minutes": 1440},
                    {"method": "popup", "minutes": 60},
                ],
            },
        }

        if norm_time:
            start_dt = datetime.strptime(f"{norm_date} {norm_time}", "%Y-%m-%d %H:%M")
            end_dt = start_dt + timedelta(minutes=duration)
            body["start"] = {
                "dateTime": start_dt.strftime("%Y-%m-%dT%H:%M:00"),
                "timeZone": self.timezone,
            }
            body["end"] = {
                "dateTime": end_dt.strftime("%Y-%m-%dT%H:%M:00"),
                "timeZone": self.timezone,
            }
        else:
            start_d = datetime.strptime(norm_date, "%Y-%m-%d").date()
            end_d = start_d + timedelta(days=1)
            body["start"] = {"date": start_d.isoformat()}
            body["end"] = {"date": end_d.isoformat()}

        session = self._get_session()
        resp = session.post(self._events_url(), json=body, timeout=20)
        resp.raise_for_status()
        created = self._map_api_item(resp.json())
        created["categoria"] = categoria.strip() or created["categoria"]
        self._last_created_id = created["id"]
        self._events_cache.clear()
        return created

    def list_events(
        self,
        fecha_desde: str | None = None,
        limite: int = 10,
    ) -> list[dict[str, Any]]:
        min_date = _normalize_date(fecha_desde or date.today().isoformat())
        lim = max(1, int(limite))
        cache_key = (min_date, lim)
        cached = self._events_cache.get(cache_key)
        if (
            cached is not None
            and self.cache_ttl_seconds > 0
            and (time.monotonic() - cached[0]) < self.cache_ttl_seconds
        ):
            return [dict(e) for e in cached[1]]

        params = {
            "timeMin": f"{min_date}T00:00:00Z",
            "maxResults": lim,
            "singleEvents": "true",
            "orderBy": "startTime",
        }
        session = self._get_session()
        resp = session.get(self._events_url(), params=params, timeout=20)
        resp.raise_for_status()
        items = resp.json().get("items") or []
        mapped = [self._map_api_item(item) for item in items]
        self._events_cache[cache_key] = (time.monotonic(), [dict(e) for e in mapped])
        return mapped

    def delete_event(self, event_id: str | None = None) -> dict[str, Any] | None:
        session = self._get_session()
        target_id = (event_id or self._last_created_id or "").strip()

        if not target_id:
            upcoming = self.list_events(limite=5)
            if not upcoming:
                return None
            target_id = str(upcoming[-1]["id"])

        get_resp = session.get(self._events_url(f"/{quote(target_id, safe='')}"), timeout=20)
        if getattr(get_resp, "status_code", 200) == 404:
            return None
        get_resp.raise_for_status()
        mapped = self._map_api_item(get_resp.json())

        del_resp = session.delete(
            self._events_url(f"/{quote(target_id, safe='')}"), timeout=20
        )
        del_resp.raise_for_status()
        if self._last_created_id == target_id:
            self._last_created_id = None
        self._events_cache.clear()
        return mapped


def build_calendar_tools(calendar_repo: CalendarStorage) -> dict[str, ToolSpec]:
    """Construye las herramientas de agenda y exámenes para el asistente."""

    def agendar_evento(
        titulo: str,
        fecha: str,
        hora: str | None = None,
        duracion_minutos: int = 60,
        categoria: str = "General",
        descripcion: str = "",
    ) -> dict[str, Any]:
        evento = calendar_repo.add_event(
            titulo=titulo,
            fecha=fecha,
            hora=hora,
            duracion_minutos=duracion_minutos,
            categoria=categoria,
            descripcion=descripcion,
        )
        return {"ok": True, "evento_agendado": evento}

    def consultar_agenda(
        fecha_desde: str | None = None,
        limite: int = 10,
    ) -> dict[str, Any]:
        eventos = calendar_repo.list_events(fecha_desde=fecha_desde, limite=limite)
        return {"ok": True, "cantidad": len(eventos), "eventos": eventos}

    def eliminar_evento(evento_id: str | None = None) -> dict[str, Any]:
        removed = calendar_repo.delete_event(event_id=evento_id)
        if removed is None:
            return {"ok": False, "mensaje": "No encontré eventos para eliminar."}
        return {"ok": True, "evento_eliminado": removed}

    specs = [
        ToolSpec(
            name="agendar_evento",
            description="Agenda un examen, entrega, clase o cita en el calendario.",
            parameters={
                "titulo": "string (requerido, ej: Examen de Cálculo II)",
                "fecha": "string YYYY-MM-DD (requerido)",
                "hora": "string HH:MM en 24h (opcional, vacío si es todo el día)",
                "duracion_minutos": "integer (opcional, por defecto 60)",
                "categoria": "string (opcional, ej: Examen, Estudio, Personal, Cita)",
                "descripcion": "string (opcional, notas o temas a estudiar)",
            },
            handler=agendar_evento,
        ),
        ToolSpec(
            name="consultar_agenda",
            description="Lista los próximos exámenes, eventos y recordatorios desde una fecha.",
            parameters={
                "fecha_desde": "string YYYY-MM-DD (opcional, por defecto hoy)",
                "limite": "integer (opcional, por defecto 10)",
            },
            handler=consultar_agenda,
        ),
        ToolSpec(
            name="eliminar_evento",
            description="Elimina un evento de la agenda por su ID o el último creado si se omite.",
            parameters={
                "evento_id": "string (opcional, ID del evento a borrar)",
            },
            handler=eliminar_evento,
        ),
    ]
    return {spec.name: spec for spec in specs}
