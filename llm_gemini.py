"""Cliente LLM real usando Google Gemini (API REST con Function Calling).

Incluye:
- Reintentos automáticos ante errores transitorios de Google (``503``, ``429``, timeouts).
- Modelo de respaldo gratuito (``gemini-flash-lite-latest``) si el modelo primario está saturado.
- Red de seguridad local (``RuleBasedMockLLM``) para que la app nunca falle con error 500
  incluso si los servidores de Gemini están temporalmente caídos.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import date
from typing import Any, Callable

import requests

from llm_mock import RuleBasedMockLLM
from tools import ToolSpec

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
FALLBACK_GEMINI_MODEL = "gemini-flash-lite-latest"
DEFAULT_DAILY_LIMIT = 150
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}


class DailyQuotaExceededError(RuntimeError):
    """Se lanza cuando se alcanza el tope diario de solicitudes al modelo."""


class DailyQuotaTracker:
    """Contador diario thread-safe para evitar consumo descontrolado de Gemini."""

    def __init__(self, max_calls_per_day: int = DEFAULT_DAILY_LIMIT) -> None:
        self.max_calls_per_day = max(1, int(max_calls_per_day))
        self._lock = threading.Lock()
        self._day = date.today().isoformat()
        self._count = 0

    def consume(self) -> int:
        today = date.today().isoformat()
        with self._lock:
            if self._day != today:
                self._day = today
                self._count = 0
            if self._count >= self.max_calls_per_day:
                raise DailyQuotaExceededError(
                    f"Se alcanzó el límite diario de {self.max_calls_per_day} consultas a la IA. "
                    "Puedes seguir usando el botón '+' para guardar gastos, ingresos o planes sin IA."
                )
            self._count += 1
            return self._count

    def remaining(self) -> int:
        today = date.today().isoformat()
        with self._lock:
            if self._day != today:
                return self.max_calls_per_day
            return max(0, self.max_calls_per_day - self._count)


def _schema_type_from_hint(hint: str) -> str:
    lower = hint.lower()
    if "number" in lower:
        return "NUMBER"
    if "integer" in lower:
        return "INTEGER"
    if "boolean" in lower:
        return "BOOLEAN"
    return "STRING"


def _tool_spec_to_gemini_declaration(spec: ToolSpec) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, hint in spec.parameters.items():
        hint_str = str(hint)
        properties[param_name] = {
            "type": _schema_type_from_hint(hint_str),
            "description": hint_str,
        }
        if "requerido" in hint_str.lower():
            required.append(param_name)

    declaration: dict[str, Any] = {
        "name": spec.name,
        "description": spec.description,
    }
    if properties:
        schema: dict[str, Any] = {
            "type": "OBJECT",
            "properties": properties,
        }
        if required:
            schema["required"] = required
        declaration["parameters"] = schema
    return declaration


def _convert_messages_to_gemini(
    messages: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Convierte el historial del agente al formato ``contents`` de Gemini."""
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role", "")
        content = str(msg.get("content", ""))

        if role == "system":
            system_parts.append(content)
            continue

        if role == "user":
            contents.append({"role": "user", "parts": [{"text": content}]})
            continue

        if role == "assistant":
            if content.startswith("CALL "):
                _, rest = content.split("CALL ", 1)
                parts = rest.split(" ", 1)
                tool_name = parts[0]
                tool_args = json.loads(parts[1]) if len(parts) > 1 else {}
                fc_part: dict[str, Any] = {
                    "functionCall": {"name": tool_name, "args": tool_args}
                }
                if msg.get("thought_signature"):
                    fc_part["thoughtSignature"] = str(msg["thought_signature"])
                contents.append({"role": "model", "parts": [fc_part]})
            else:
                contents.append({"role": "model", "parts": [{"text": content}]})
            continue

        if role == "tool":
            tool_name = str(msg.get("name", "tool"))
            try:
                response_obj = json.loads(content)
            except json.JSONDecodeError:
                response_obj = {"result": content}
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "name": tool_name,
                                "response": response_obj,
                            }
                        }
                    ],
                }
            )

    weekday_es = (
        "lunes",
        "martes",
        "miércoles",
        "jueves",
        "viernes",
        "sábado",
        "domingo",
    )[date.today().weekday()]
    today_hint = (
        f"Fecha de hoy: {date.today().isoformat()} ({weekday_es}). "
        "Si el usuario dice 'mañana', 'el viernes' o 'ayer', calcula la fecha YYYY-MM-DD exacta. "
        "Responde siempre en español claro y breve (estilo chat móvil)."
    )
    system_parts.append(today_hint)
    return "\n\n".join(system_parts), contents


class GeminiLLMClient:
    """Cerebro real conectado a Gemini con reintentos, modelo de respaldo y fallback local."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: int = 18,
        http_post: Callable[..., Any] | None = None,
        quota_tracker: DailyQuotaTracker | None = None,
        retry_delay_seconds: float = 0.7,
        enable_local_fallback: bool = True,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError(
                "Falta configurar GEMINI_API_KEY para usar GeminiLLMClient."
            )
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.timeout_seconds = timeout_seconds
        self._http_post = http_post or requests.post
        self.retry_delay_seconds = max(0.0, float(retry_delay_seconds))
        self.enable_local_fallback = enable_local_fallback
        self._local_fallback = RuleBasedMockLLM()
        daily_limit = int(os.getenv("GEMINI_DAILY_LIMIT", str(DEFAULT_DAILY_LIMIT)))
        self.quota_tracker = quota_tracker or DailyQuotaTracker(daily_limit)

    def _attempt_models(self) -> list[str]:
        candidates = [self.model, self.model]
        if self.model != FALLBACK_GEMINI_MODEL:
            candidates.append(FALLBACK_GEMINI_MODEL)
        return candidates

    def _post_with_retries(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        models_to_try = self._attempt_models()
        last_exc: Exception | None = None

        for idx, target_model in enumerate(models_to_try):
            url = f"{GEMINI_API_BASE}/{target_model}:generateContent"
            try:
                response = self._http_post(
                    url,
                    headers={"x-goog-api-key": self.api_key},
                    json=payload,
                    timeout=self.timeout_seconds,
                )
                status = getattr(response, "status_code", 200)
                if status in TRANSIENT_HTTP_CODES:
                    if idx < len(models_to_try) - 1 and self.retry_delay_seconds > 0:
                        time.sleep(self.retry_delay_seconds)
                    continue
                response.raise_for_status()
                return response.json()
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_exc = exc
                if idx < len(models_to_try) - 1 and self.retry_delay_seconds > 0:
                    time.sleep(self.retry_delay_seconds)
                continue
            except requests.HTTPError as exc:
                last_exc = exc
                resp = getattr(exc, "response", None)
                code = getattr(resp, "status_code", 500)
                if code in TRANSIENT_HTTP_CODES and idx < len(models_to_try) - 1:
                    if self.retry_delay_seconds > 0:
                        time.sleep(self.retry_delay_seconds)
                    continue
                break

        if not self.enable_local_fallback and last_exc is not None:
            raise last_exc
        return None

    def decide(
        self, messages: list[dict[str, Any]], tools: dict[str, ToolSpec]
    ) -> dict[str, Any]:
        self.quota_tracker.consume()
        system_instruction, contents = _convert_messages_to_gemini(messages)
        declarations = [
            _tool_spec_to_gemini_declaration(spec) for spec in tools.values()
        ]

        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_instruction}]},
            "contents": contents,
        }
        if declarations:
            payload["tools"] = [{"functionDeclarations": declarations}]

        data = self._post_with_retries(payload)
        if data is None:
            # Red de seguridad: si Gemini está saturado (503/429/timeout), resolvemos localmente
            # (incluyendo redactar la respuesta si una herramienta ya se ejecutó en el paso previo).
            return self._local_fallback.decide(messages, tools)

        candidates = data.get("candidates") or []
        if not candidates:
            return self._local_fallback.decide(messages, tools)

        parts = candidates[0].get("content", {}).get("parts", [])
        for part in parts:
            if "functionCall" in part:
                call = part["functionCall"]
                decision: dict[str, Any] = {
                    "type": "tool_call",
                    "name": call["name"],
                    "arguments": call.get("args") or {},
                }
                if "thoughtSignature" in part:
                    decision["thought_signature"] = str(part["thoughtSignature"])
                return decision

        text_parts = [p["text"] for p in parts if "text" in p]
        answer = "\n".join(text_parts).strip() or "Listo."
        return {"type": "final_answer", "content": answer}
