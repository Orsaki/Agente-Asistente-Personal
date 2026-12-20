"""Servidor FastAPI para el agente controlador de gastos (Fase 3).

Expone:
- Mini app web privada (PWA) en ``GET /`` para usar desde un ícono en el celular.
- API JSON (``/api/chat``, ``/api/summary``, ``/api/expenses``) protegida por ``APP_ACCESS_TOKEN``.
- Webhook opcional de Telegram (``POST /webhook/telegram``) restringido a ``TELEGRAM_ALLOWED_USER_IDS``.
"""

from __future__ import annotations

import hmac
import os
import threading
from pathlib import Path
from typing import Any, Callable

import requests
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import ExpenseAgent
from calendar_tools import (
    DEFAULT_AGENDA_PATH,
    CalendarStorage,
    GoogleCalendarRepository,
    LocalCalendarRepository,
)
from config import load_dotenv
from llm_gemini import GeminiLLMClient
from llm_mock import LLMClient, RuleBasedMockLLM
from sheets_repo import GoogleSheetsRepository
from tools import DEFAULT_STORAGE_PATH, ExpenseRepository, ExpenseStorage, build_tool_registry

STATIC_DIR = Path(__file__).resolve().parent / "static"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)


def _create_default_storage() -> tuple[ExpenseStorage, str]:
    backend = os.getenv("STORAGE_BACKEND", "csv").strip().lower()
    if backend == "sheets":
        return GoogleSheetsRepository(), "sheets"
    return ExpenseRepository(DEFAULT_STORAGE_PATH), "csv"


def _create_default_calendar() -> tuple[CalendarStorage, str]:
    backend = os.getenv("CALENDAR_BACKEND", "local").strip().lower()
    if backend == "gcal":
        return GoogleCalendarRepository(), "gcal"
    return LocalCalendarRepository(DEFAULT_AGENDA_PATH), "local"


def _create_default_llm() -> tuple[LLMClient, str]:
    if os.getenv("GEMINI_API_KEY"):
        return GeminiLLMClient(), "gemini"
    return RuleBasedMockLLM(), "mock"


def _parse_allowed_telegram_ids(raw: str | None) -> set[int]:
    if not raw:
        return set()
    ids: set[int] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if cleaned.lstrip("-").isdigit():
            ids.add(int(cleaned))
    return ids


def create_app(
    repo: ExpenseStorage | None = None,
    calendar_repo: CalendarStorage | None = None,
    llm: LLMClient | None = None,
    access_token: str | None = None,
    telegram_bot_token: str | None = None,
    telegram_allowed_user_ids: set[int] | None = None,
    telegram_webhook_secret: str | None = None,
    telegram_post: Callable[..., Any] | None = None,
) -> FastAPI:
    """Construye la aplicación FastAPI lista para ejecución local, nube o pruebas."""
    load_dotenv()

    if repo is None:
        active_repo, storage_label = _create_default_storage()
    else:
        active_repo = repo
        storage_label = "sheets" if isinstance(repo, GoogleSheetsRepository) else "csv"

    if calendar_repo is None:
        active_calendar, calendar_label = _create_default_calendar()
    else:
        active_calendar = calendar_repo
        calendar_label = (
            "gcal" if isinstance(calendar_repo, GoogleCalendarRepository) else "local"
        )

    if llm is None:
        active_llm, llm_label = _create_default_llm()
    else:
        active_llm = llm
        llm_label = type(llm).__name__

    tools = build_tool_registry(active_repo, calendar_repo=active_calendar)
    agent = ExpenseAgent(llm=active_llm, tools=tools, verbose=False)
    lock = threading.Lock()

    resolved_token = (
        access_token if access_token is not None else os.getenv("APP_ACCESS_TOKEN", "")
    )
    resolved_tg_token = (
        telegram_bot_token
        if telegram_bot_token is not None
        else os.getenv("TELEGRAM_BOT_TOKEN", "")
    )
    resolved_tg_allowed = (
        telegram_allowed_user_ids
        if telegram_allowed_user_ids is not None
        else _parse_allowed_telegram_ids(os.getenv("TELEGRAM_ALLOWED_USER_IDS"))
    )
    resolved_tg_secret = (
        telegram_webhook_secret
        if telegram_webhook_secret is not None
        else os.getenv("TELEGRAM_WEBHOOK_SECRET", "")
    )
    tg_http_post = telegram_post or requests.post

    app = FastAPI(title="Agente Controlador de Gastos")
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def _require_access(x_access_token: str | None) -> None:
        if not resolved_token:
            return
        if not x_access_token or not hmac.compare_digest(x_access_token, resolved_token):
            raise HTTPException(status_code=401, detail="Acceso no autorizado.")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "ok": True,
            "storage": storage_label,
            "calendar": calendar_label,
            "llm": llm_label,
            "pin_required": bool(resolved_token),
        }

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        return {
            "storage": storage_label,
            "calendar": calendar_label,
            "llm": llm_label,
            "pin_required": bool(resolved_token),
        }

    @app.post("/api/chat")
    def api_chat(
        payload: ChatRequest,
        x_access_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_access(x_access_token)
        with lock:
            reply = agent.handle_message(payload.message)
            summary = active_repo.summarize()
            recent = active_repo.query_expenses(limite=6)
            agenda = active_calendar.list_events(limite=6)
        return {
            "reply": reply,
            "summary": summary,
            "recent": recent,
            "agenda": agenda,
        }

    @app.get("/api/agenda")
    def api_agenda(
        fecha_desde: str | None = None,
        limite: int = 10,
        x_access_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_access(x_access_token)
        with lock:
            eventos = active_calendar.list_events(
                fecha_desde=fecha_desde, limite=limite
            )
        return {"cantidad": len(eventos), "eventos": eventos}

    @app.get("/api/summary")
    def api_summary(
        categoria: str | None = None,
        x_access_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_access(x_access_token)
        with lock:
            return active_repo.summarize(categoria=categoria)

    @app.get("/api/expenses")
    def api_expenses(
        categoria: str | None = None,
        fecha_desde: str | None = None,
        limite: int = 10,
        x_access_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        _require_access(x_access_token)
        with lock:
            gastos = active_repo.query_expenses(
                categoria=categoria, fecha_desde=fecha_desde, limite=limite
            )
        return {"cantidad": len(gastos), "gastos": gastos}

    @app.post("/webhook/telegram")
    def telegram_webhook(
        update: dict[str, Any],
        x_telegram_bot_api_secret_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if resolved_tg_secret:
            if not x_telegram_bot_api_secret_token or not hmac.compare_digest(
                x_telegram_bot_api_secret_token, resolved_tg_secret
            ):
                raise HTTPException(status_code=403, detail="Secret token inválido.")

        message = update.get("message") or update.get("edited_message")
        if not isinstance(message, dict):
            return {"ok": True, "ignored": "no_message"}

        text = str(message.get("text") or "").strip()
        chat_id = (message.get("chat") or {}).get("id")
        sender_id = (message.get("from") or {}).get("id")

        if not text or chat_id is None:
            return {"ok": True, "ignored": "empty"}

        if resolved_tg_allowed and sender_id not in resolved_tg_allowed:
            return {"ok": True, "ignored": "unauthorized_user"}

        with lock:
            reply = agent.handle_message(text)

        if resolved_tg_token:
            tg_url = f"https://api.telegram.org/bot{resolved_tg_token}/sendMessage"
            resp = tg_http_post(
                tg_url,
                json={"chat_id": chat_id, "text": reply},
                timeout=15,
            )
            resp.raise_for_status()

        return {"ok": True, "reply": reply}

    return app


app = create_app()
