"""Servidor FastAPI endurecido para Mi Asistente Personal (Personal + Compartida).

Controles de seguridad implementados:
- Fail-closed: si falta ``APP_ACCESS_TOKEN``, todos los endpoints privados responden ``503``.
- Sesiones firmadas con cookies ``HttpOnly; SameSite=Lax`` (``Secure`` en HTTPS) y
  validación CSRF (``X-Requested-With: fetch``) en operaciones mutantes.
- Rate limiting anti fuerza bruta en login y límite por minuto + tope diario en Gemini.
- Webhook de Telegram cerrado por defecto salvo que estén configurados token, secreto y lista blanca.
- Sesiones de conversación aisladas por ``(rol, cuenta)``.
- Cabeceras de seguridad HTTP (CSP, X-Frame-Options, nosniff, Referrer-Policy).
"""

from __future__ import annotations

import base64
from collections import deque
import hashlib
import hmac
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import requests
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import ExpenseAgent, build_system_prompt
from calendar_tools import (
    DEFAULT_AGENDA_PATH,
    CalendarStorage,
    GoogleCalendarRepository,
    LocalCalendarRepository,
)
from config import load_dotenv
from llm_gemini import (
    DEFAULT_DAILY_LIMIT,
    DailyQuotaExceededError,
    DailyQuotaTracker,
    GeminiLLMClient,
)
from llm_mock import LLMClient, RuleBasedMockLLM
from sheets_repo import GoogleSheetsRepository
from tools import (
    DEFAULT_STORAGE_PATH,
    ExpenseRepository,
    ExpenseStorage,
    build_monthly_insights,
    build_tool_registry,
    normalize_account,
    normalize_record_type,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_COOKIE_NAME = "asistente_session"
SESSION_TTL_SECONDS = 30 * 24 * 3600


class LoginRequest(BaseModel):
    pin: str = Field(..., min_length=1, max_length=128)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    cuenta: str = Field(default="personal")


class RecordCreateRequest(BaseModel):
    monto: float = Field(..., gt=0)
    descripcion: str = Field(default="", max_length=200)
    categoria: str = Field(default="Otros", max_length=80)
    moneda: str = Field(default="PEN", max_length=10)
    fecha: str | None = None
    tipo: str = Field(default="gasto")
    cuenta: str = Field(default="personal")


class BudgetUpdateRequest(BaseModel):
    monto: float = Field(..., gt=0)
    moneda: str = Field(default="PEN", max_length=10)
    cuenta: str = Field(default="personal")


class EventCreateRequest(BaseModel):
    titulo: str = Field(..., min_length=1, max_length=200)
    fecha: str = Field(..., min_length=10, max_length=10)
    hora: str | None = None
    duracion_minutos: int = Field(default=60, ge=15, le=1440)
    categoria: str = Field(default="Personal", max_length=60)
    descripcion: str = Field(default="", max_length=500)


class SlidingWindowLimiter:
    """Rate limiter en memoria con ventana deslizante y protección de hilos."""

    def __init__(self, max_events: int, window_seconds: int) -> None:
        self.max_events = max(1, int(max_events))
        self.window_seconds = max(1, int(window_seconds))
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = {}

    def _prune(self, bucket: deque[float], now: float) -> None:
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    def is_limited(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            bucket = self._buckets.get(key)
            if not bucket:
                return False
            self._prune(bucket, now)
            return len(bucket) >= self.max_events

    def record(self, key: str) -> int:
        now = time.monotonic()
        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            self._prune(bucket, now)
            bucket.append(now)
            return len(bucket)

    def allow_or_record(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            bucket = self._buckets.setdefault(key, deque())
            self._prune(bucket, now)
            if len(bucket) >= self.max_events:
                return False
            bucket.append(now)
            return True

    def reset(self, key: str) -> None:
        with self._lock:
            self._buckets.pop(key, None)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode((text + padding).encode("ascii"))


def _derive_session_key(owner_token: str, explicit_secret: str = "") -> bytes:
    seed = (explicit_secret or owner_token).encode("utf-8")
    return hmac.new(seed, b"asistente-session-signing-key-v1", hashlib.sha256).digest()


def _sign_session_cookie(role: str, signing_key: bytes, ttl: int = SESSION_TTL_SECONDS) -> str:
    payload = {"role": role, "exp": int(time.time()) + ttl}
    body = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = _b64url_encode(hmac.new(signing_key, body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{sig}"


def _verify_session_cookie(cookie_val: str | None, signing_key: bytes) -> str | None:
    if not cookie_val or "." not in cookie_val:
        return None
    parts = cookie_val.split(".", 1)
    if len(parts) != 2:
        return None
    body, sig = parts
    expected_sig = _b64url_encode(
        hmac.new(signing_key, body.encode("ascii"), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(sig, expected_sig):
        return None
    try:
        data = json.loads(_b64url_decode(body).decode("utf-8"))
    except Exception:
        return None
    if int(data.get("exp", 0)) < int(time.time()):
        return None
    role = str(data.get("role", ""))
    return role if role in ("owner", "partner") else None


def _client_ip(request: Request | None) -> str:
    if request is None:
        return "local-test"
    fwd = request.headers.get("x-forwarded-for", "").strip()
    if fwd:
        return fwd.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def _is_https_request(request: Request | None) -> bool:
    if request is None:
        return False
    proto = request.headers.get("x-forwarded-proto", "").strip().lower()
    if proto:
        return proto == "https"
    return request.url.scheme == "https"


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


def _create_default_llm(quota_tracker: DailyQuotaTracker) -> tuple[LLMClient, str]:
    if os.getenv("GEMINI_API_KEY"):
        return GeminiLLMClient(quota_tracker=quota_tracker), "gemini"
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
    partner_access_token: str | None = None,
    session_secret: str | None = None,
    telegram_bot_token: str | None = None,
    telegram_allowed_user_ids: set[int] | None = None,
    telegram_webhook_secret: str | None = None,
    telegram_post: Callable[..., Any] | None = None,
    chat_rate_limit_per_min: int | None = None,
    gemini_daily_limit: int | None = None,
) -> FastAPI:
    """Construye la aplicación FastAPI endurecida para producción y pruebas."""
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

    daily_cap = (
        gemini_daily_limit
        if gemini_daily_limit is not None
        else int(os.getenv("GEMINI_DAILY_LIMIT", str(DEFAULT_DAILY_LIMIT)))
    )
    shared_quota = DailyQuotaTracker(daily_cap)

    def _make_llm() -> tuple[LLMClient, str]:
        if llm is not None:
            return llm, type(llm).__name__
        return _create_default_llm(shared_quota)

    llm_owner_personal, llm_label = _make_llm()
    llm_owner_pareja, _ = _make_llm()
    llm_partner_pareja, _ = _make_llm()

    # Sesiones de agente aisladas por (rol, cuenta) para no mezclar contexto entre usuarios.
    agents: dict[tuple[str, str], ExpenseAgent] = {
        ("owner", "personal"): ExpenseAgent(
            llm=llm_owner_personal,
            tools=build_tool_registry(
                active_repo, calendar_repo=active_calendar, cuenta="personal"
            ),
            verbose=False,
            system_prompt=build_system_prompt("personal", has_calendar=True),
        ),
        ("owner", "pareja"): ExpenseAgent(
            llm=llm_owner_pareja,
            tools=build_tool_registry(
                active_repo, calendar_repo=None, cuenta="pareja"
            ),
            verbose=False,
            system_prompt=build_system_prompt("pareja", has_calendar=False),
        ),
        ("partner", "pareja"): ExpenseAgent(
            llm=llm_partner_pareja,
            tools=build_tool_registry(
                active_repo, calendar_repo=None, cuenta="pareja"
            ),
            verbose=False,
            system_prompt=build_system_prompt("pareja", has_calendar=False),
        ),
    }
    lock = threading.Lock()

    resolved_owner_token = (
        access_token if access_token is not None else os.getenv("APP_ACCESS_TOKEN", "")
    ).strip()
    resolved_partner_token = (
        partner_access_token
        if partner_access_token is not None
        else os.getenv("PARTNER_ACCESS_TOKEN", "")
    ).strip()
    if resolved_owner_token and resolved_partner_token and hmac.compare_digest(
        resolved_owner_token, resolved_partner_token
    ):
        raise ValueError("PARTNER_ACCESS_TOKEN no puede ser igual a APP_ACCESS_TOKEN.")

    resolved_session_secret = (
        session_secret
        if session_secret is not None
        else os.getenv("SESSION_SECRET", "")
    ).strip()
    signing_key = (
        _derive_session_key(resolved_owner_token, resolved_session_secret)
        if resolved_owner_token
        else b""
    )

    resolved_tg_token = (
        telegram_bot_token
        if telegram_bot_token is not None
        else os.getenv("TELEGRAM_BOT_TOKEN", "")
    ).strip()
    resolved_tg_allowed = (
        telegram_allowed_user_ids
        if telegram_allowed_user_ids is not None
        else _parse_allowed_telegram_ids(os.getenv("TELEGRAM_ALLOWED_USER_IDS"))
    )
    resolved_tg_secret = (
        telegram_webhook_secret
        if telegram_webhook_secret is not None
        else os.getenv("TELEGRAM_WEBHOOK_SECRET", "")
    ).strip()
    tg_http_post = telegram_post or requests.post

    chat_rpm = (
        chat_rate_limit_per_min
        if chat_rate_limit_per_min is not None
        else int(os.getenv("CHAT_RATE_LIMIT_PER_MIN", "20"))
    )
    login_fail_limiter = SlidingWindowLimiter(max_events=8, window_seconds=300)
    global_login_fail_limiter = SlidingWindowLimiter(max_events=20, window_seconds=300)
    chat_limiter = SlidingWindowLimiter(max_events=chat_rpm, window_seconds=60)

    app = FastAPI(
        title="Mi Asistente Personal",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Callable[..., Any]) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'; "
            "form-action 'self'"
        )
        return response

    def _ensure_auth_configured() -> None:
        """Fail-closed: impide cualquier acceso si falta el PIN principal."""
        if not resolved_owner_token:
            raise HTTPException(
                status_code=503,
                detail="Servidor sin APP_ACCESS_TOKEN configurado. Define un PIN seguro para activar la aplicación.",
            )

    def _verify_pin_value(candidate: str, client_ip: str) -> str:
        _ensure_auth_configured()
        if login_fail_limiter.is_limited(client_ip) or global_login_fail_limiter.is_limited("global"):
            raise HTTPException(
                status_code=429,
                detail="Demasiados intentos fallidos. Espera 5 minutos antes de reintentar.",
            )
        clean = candidate.strip()
        if clean and hmac.compare_digest(clean, resolved_owner_token):
            login_fail_limiter.reset(client_ip)
            return "owner"
        if resolved_partner_token and clean and hmac.compare_digest(
            clean, resolved_partner_token
        ):
            login_fail_limiter.reset(client_ip)
            return "partner"

        login_fail_limiter.record(client_ip)
        global_login_fail_limiter.record("global")
        raise HTTPException(status_code=401, detail="PIN incorrecto o requerido.")

    def _require_role(
        request: Request = None,
        x_access_token: str | None = None,
        x_requested_with: str | None = None,
        mutating: bool = False,
    ) -> str:
        """Autentica mediante cookie HttpOnly firmada (+ CSRF) o cabecera X-Access-Token."""
        _ensure_auth_configured()
        ip = _client_ip(request)

        # 1) Cookie HttpOnly firmada (flujo principal del navegador/PWA)
        if request is not None and signing_key:
            cookie_role = _verify_session_cookie(
                request.cookies.get(SESSION_COOKIE_NAME), signing_key
            )
            if cookie_role is not None:
                if mutating:
                    csrf_hdr = (
                        x_requested_with
                        or request.headers.get("x-requested-with")
                        or ""
                    ).strip().lower()
                    if csrf_hdr != "fetch":
                        raise HTTPException(
                            status_code=403, detail="Cabecera CSRF faltante."
                        )
                return cookie_role

        # 2) Cabecera X-Access-Token (clientes API / pruebas)
        if x_access_token is not None:
            return _verify_pin_value(x_access_token, ip)

        raise HTTPException(status_code=401, detail="Autenticación requerida.")

    def _resolve_account(role: str, requested: str | None) -> str:
        if role == "partner":
            if requested and normalize_account(requested) != "pareja":
                raise HTTPException(
                    status_code=403,
                    detail="Tu acceso está habilitado únicamente para la cuenta compartida.",
                )
            return "pareja"
        return normalize_account(requested)

    def _require_owner(role: str) -> None:
        if role != "owner":
            raise HTTPException(
                status_code=403,
                detail="Esta sección es exclusiva de la cuenta personal.",
            )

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
            "auth_configured": bool(resolved_owner_token),
            "pin_required": True,
        }

    @app.get("/ping")
    def ping() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        return {
            "storage": storage_label,
            "calendar": calendar_label,
            "llm": llm_label,
            "auth_configured": bool(resolved_owner_token),
            "pin_required": True,
        }

    @app.post("/api/auth/login")
    def api_auth_login(
        payload: LoginRequest,
        response: Response,
        request: Request = None,
    ) -> dict[str, Any]:
        role = _verify_pin_value(payload.pin, _client_ip(request))
        cookie_token = _sign_session_cookie(role, signing_key)
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=cookie_token,
            max_age=SESSION_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=_is_https_request(request),
            path="/",
        )
        return {"ok": True, "role": role}

    @app.post("/api/auth/logout")
    def api_auth_logout(response: Response) -> dict[str, Any]:
        response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
        return {"ok": True}

    @app.get("/api/auth/me")
    def api_auth_me(
        request: Request = None,
        x_access_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_role(request=request, x_access_token=x_access_token)
        allowed = ["personal", "pareja"] if role == "owner" else ["pareja"]
        previews: dict[str, Any] = {}
        with lock:
            for acc in allowed:
                previews[acc] = active_repo.summarize(cuenta=acc)
        return {
            "role": role,
            "allowed_accounts": allowed,
            "calendar_enabled": role == "owner",
            "previews": previews,
        }

    fast_parser = RuleBasedMockLLM()

    def _try_fast_path(
        agent: ExpenseAgent, text: str, acc: str
    ) -> str | None:
        """Atajo instantáneo (<0.5s) para gastos/ingresos/presupuestos simples e inequívocos.

        Todo mensaje complejo, pregunta, plan de calendario o frase ambigua sigue
        pasando por el cerebro completo (Gemini Function Calling).
        """
        clean = text.strip()
        lower = clean.lower()
        # Si hay pregunta, múltiples cláusulas o aclaración pendiente, usar el agente completo.
        if (
            not clean
            or len(clean) > 90
            or "?" in clean
            or "¿" in clean
            or " y " in lower
            or fast_parser._get_pending_clarification_text(agent.messages) is not None
        ):
            return None

        # Si hay cualquier señal de calendario (en personal), delegar a Gemini.
        has_cal = "agendar_evento" in agent.tools
        if has_cal and fast_parser._has_calendar_signal(lower):
            return None

        decision = fast_parser.decide(
            [{"role": "user", "content": clean}], agent.tools
        )
        if decision.get("type") != "tool_call":
            return None

        tool_name = str(decision.get("name", ""))
        if tool_name not in (
            "registrar_gasto",
            "registrar_ingreso",
            "definir_presupuesto",
        ):
            return None

        tool_args = decision.get("arguments") or {}
        spec = agent.tools.get(tool_name)
        if spec is None:
            return None

        obs = spec.handler(**tool_args)
        reply = fast_parser._format_tool_observation(
            {"name": tool_name, "content": json.dumps(obs, ensure_ascii=False)}
        )
        agent.messages.append({"role": "user", "content": clean})
        agent.messages.append({"role": "assistant", "content": reply})
        agent._trim_history()
        return reply

    @app.post("/api/chat")
    def api_chat(
        payload: ChatRequest,
        request: Request = None,
        x_access_token: str | None = Header(default=None),
        x_requested_with: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_role(
            request=request,
            x_access_token=x_access_token,
            x_requested_with=x_requested_with,
            mutating=True,
        )
        acc = _resolve_account(role, payload.cuenta)
        rate_key = f"{role}:{_client_ip(request)}"
        if not chat_limiter.allow_or_record(rate_key):
            raise HTTPException(
                status_code=429,
                detail="Límite de mensajes por minuto alcanzado. Espera unos segundos.",
            )

        with lock:
            agent = agents[(role, acc)]
            prev_len = len(agent.messages)
            calendar_touched = False

            fast_reply = _try_fast_path(agent, payload.message, acc)
            if fast_reply is not None:
                reply = fast_reply
            else:
                try:
                    reply = agent.handle_message(payload.message)
                except DailyQuotaExceededError as exc:
                    raise HTTPException(status_code=429, detail=str(exc)) from exc
                except Exception as exc:
                    raise HTTPException(
                        status_code=502,
                        detail=f"El servicio externo tardó en responder. Intenta de nuevo en unos segundos ({type(exc).__name__}).",
                    ) from exc
                new_msgs = agent.messages[prev_len:]
                calendar_touched = any(
                    m.get("role") == "tool"
                    and m.get("name")
                    in ("agendar_evento", "eliminar_evento", "consultar_agenda")
                    for m in new_msgs
                )

            summary = active_repo.summarize(cuenta=acc)
            recent = active_repo.query_expenses(limite=10, cuenta=acc, tipo="todos")
            agenda = (
                active_calendar.list_events(limite=20)
                if calendar_touched and role == "owner" and acc == "personal"
                else []
            )
        return {
            "reply": reply,
            "cuenta": acc,
            "summary": summary,
            "recent": recent,
            "agenda": agenda,
        }

    @app.get("/api/summary")
    def api_summary(
        categoria: str | None = None,
        cuenta: str | None = None,
        mes: str | None = None,
        request: Request = None,
        x_access_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_role(request=request, x_access_token=x_access_token)
        acc = _resolve_account(role, cuenta)
        with lock:
            return active_repo.summarize(categoria=categoria, cuenta=acc, mes=mes)

    @app.get("/api/insights")
    def api_insights(
        cuenta: str | None = None,
        mes: str | None = None,
        request: Request = None,
        x_access_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_role(request=request, x_access_token=x_access_token)
        acc = _resolve_account(role, cuenta)
        with lock:
            all_rows = active_repo.read_all()
            budget = active_repo.get_budget(cuenta=acc)
            return build_monthly_insights(all_rows, budget, cuenta=acc, mes=mes)

    @app.get("/api/expenses")
    def api_expenses(
        categoria: str | None = None,
        fecha_desde: str | None = None,
        mes: str | None = None,
        tipo: str = "gasto",
        cuenta: str | None = None,
        limite: int = 20,
        request: Request = None,
        x_access_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_role(request=request, x_access_token=x_access_token)
        acc = _resolve_account(role, cuenta)
        with lock:
            gastos = active_repo.query_expenses(
                categoria=categoria,
                fecha_desde=fecha_desde,
                limite=limite,
                cuenta=acc,
                tipo=tipo,
                mes=mes,
            )
        return {"cuenta": acc, "cantidad": len(gastos), "gastos": gastos}

    @app.post("/api/records")
    def api_create_record(
        payload: RecordCreateRequest,
        request: Request = None,
        x_access_token: str | None = Header(default=None),
        x_requested_with: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_role(
            request=request,
            x_access_token=x_access_token,
            x_requested_with=x_requested_with,
            mutating=True,
        )
        acc = _resolve_account(role, payload.cuenta)
        rec_type = normalize_record_type(payload.tipo)
        cat = "Ingreso" if rec_type == "ingreso" else (payload.categoria.strip() or "Otros")
        desc = payload.descripcion.strip() or ("Ingreso" if rec_type == "ingreso" else cat)
        with lock:
            record = active_repo.add_expense(
                monto=payload.monto,
                descripcion=desc,
                categoria=cat,
                moneda=payload.moneda,
                fecha=payload.fecha,
                tipo=rec_type,
                cuenta=acc,
            )
            summary = active_repo.summarize(cuenta=acc)
        return {"ok": True, "record": record, "summary": summary}

    @app.delete("/api/records/{record_id}")
    def api_delete_record(
        record_id: str,
        cuenta: str | None = None,
        request: Request = None,
        x_access_token: str | None = Header(default=None),
        x_requested_with: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_role(
            request=request,
            x_access_token=x_access_token,
            x_requested_with=x_requested_with,
            mutating=True,
        )
        acc = _resolve_account(role, cuenta)
        with lock:
            removed = active_repo.delete_by_id(record_id, cuenta=acc)
            if removed is None:
                raise HTTPException(status_code=404, detail="Movimiento no encontrado.")
            summary = active_repo.summarize(cuenta=acc)
        return {"ok": True, "deleted": removed, "summary": summary}

    @app.post("/api/budget")
    def api_set_budget(
        payload: BudgetUpdateRequest,
        request: Request = None,
        x_access_token: str | None = Header(default=None),
        x_requested_with: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_role(
            request=request,
            x_access_token=x_access_token,
            x_requested_with=x_requested_with,
            mutating=True,
        )
        acc = _resolve_account(role, payload.cuenta)
        with lock:
            active_repo.set_budget(
                monto=payload.monto, moneda=payload.moneda, cuenta=acc
            )
            summary = active_repo.summarize(cuenta=acc)
        return {"ok": True, "summary": summary}

    @app.get("/api/agenda")
    def api_agenda(
        fecha_desde: str | None = None,
        limite: int = 80,
        request: Request = None,
        x_access_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_role(request=request, x_access_token=x_access_token)
        _require_owner(role)
        with lock:
            eventos = active_calendar.list_events(
                fecha_desde=fecha_desde, limite=min(max(1, limite), 150)
            )
        return {"cantidad": len(eventos), "eventos": eventos}

    @app.post("/api/events")
    def api_create_event(
        payload: EventCreateRequest,
        request: Request = None,
        x_access_token: str | None = Header(default=None),
        x_requested_with: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_role(
            request=request,
            x_access_token=x_access_token,
            x_requested_with=x_requested_with,
            mutating=True,
        )
        _require_owner(role)
        with lock:
            event = active_calendar.add_event(
                titulo=payload.titulo,
                fecha=payload.fecha,
                hora=payload.hora,
                duracion_minutos=payload.duracion_minutos,
                categoria=payload.categoria,
                descripcion=payload.descripcion,
            )
            eventos = active_calendar.list_events(limite=80)
        return {"ok": True, "evento": event, "eventos": eventos}

    @app.delete("/api/events/{event_id}")
    def api_delete_event(
        event_id: str,
        request: Request = None,
        x_access_token: str | None = Header(default=None),
        x_requested_with: str | None = Header(default=None),
    ) -> dict[str, Any]:
        role = _require_role(
            request=request,
            x_access_token=x_access_token,
            x_requested_with=x_requested_with,
            mutating=True,
        )
        _require_owner(role)
        with lock:
            removed = active_calendar.delete_event(event_id=event_id)
            if removed is None:
                raise HTTPException(status_code=404, detail="Evento no encontrado.")
            eventos = active_calendar.list_events(limite=80)
        return {"ok": True, "deleted": removed, "eventos": eventos}

    @app.post("/webhook/telegram")
    def telegram_webhook(
        update: dict[str, Any],
        x_telegram_bot_api_secret_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        # Fail-closed: deshabilitado mientras falte cualquiera de los 3 controles obligatorios.
        if not resolved_tg_token or not resolved_tg_secret or not resolved_tg_allowed:
            raise HTTPException(
                status_code=503,
                detail="Webhook de Telegram deshabilitado: configura TELEGRAM_BOT_TOKEN, TELEGRAM_WEBHOOK_SECRET y TELEGRAM_ALLOWED_USER_IDS.",
            )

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

        if sender_id not in resolved_tg_allowed:
            return {"ok": True, "ignored": "unauthorized_user"}

        if not chat_limiter.allow_or_record(f"tg:{sender_id}"):
            raise HTTPException(
                status_code=429, detail="Límite de mensajes de Telegram excedido."
            )

        with lock:
            try:
                reply = agents[("owner", "personal")].handle_message(text)
            except DailyQuotaExceededError as exc:
                reply = str(exc)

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
