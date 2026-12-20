"""Cliente LLM real usando Google Gemini (API REST con Function Calling).

Implementa el mismo protocolo ``LLMClient`` que ``RuleBasedMockLLM``,
por lo que funciona sin modificar el bucle de ``ExpenseAgent``.
"""

from __future__ import annotations

import json
import os
import threading
from datetime import date
from typing import Any, Callable

import requests

from tools import ToolSpec

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_DAILY_LIMIT = 150
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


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
    call_signatures: dict[int, str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Convierte el historial del agente al formato ``contents`` de Gemini."""
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    sig_map = call_signatures or {}
    call_index = 0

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
                if call_index in sig_map:
                    fc_part["thoughtSignature"] = sig_map[call_index]
                call_index += 1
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
    """Cerebro real conectado a Gemini con soporte nativo de herramientas."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout_seconds: int = 30,
        http_post: Callable[..., Any] | None = None,
        quota_tracker: DailyQuotaTracker | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        if not self.api_key:
            raise RuntimeError(
                "Falta configurar GEMINI_API_KEY para usar GeminiLLMClient."
            )
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.timeout_seconds = timeout_seconds
        self._http_post = http_post or requests.post
        self._call_signatures: dict[int, str] = {}
        daily_limit = int(os.getenv("GEMINI_DAILY_LIMIT", str(DEFAULT_DAILY_LIMIT)))
        self.quota_tracker = quota_tracker or DailyQuotaTracker(daily_limit)

    def decide(
        self, messages: list[dict[str, Any]], tools: dict[str, ToolSpec]
    ) -> dict[str, Any]:
        self.quota_tracker.consume()
        system_instruction, contents = _convert_messages_to_gemini(
            messages, call_signatures=self._call_signatures
        )
        declarations = [
            _tool_spec_to_gemini_declaration(spec) for spec in tools.values()
        ]

        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_instruction}]},
            "contents": contents,
        }
        if declarations:
            payload["tools"] = [{"functionDeclarations": declarations}]

        url = f"{GEMINI_API_BASE}/{self.model}:generateContent"
        response = self._http_post(
            url,
            headers={"x-goog-api-key": self.api_key},
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()

        candidates = data.get("candidates") or []
        if not candidates:
            return {
                "type": "final_answer",
                "content": "No recibí respuesta del modelo. Intenta nuevamente.",
            }

        parts = candidates[0].get("content", {}).get("parts", [])
        prior_calls = sum(
            1
            for m in messages
            if m.get("role") == "assistant" and str(m.get("content", "")).startswith("CALL ")
        )
        for part in parts:
            if "functionCall" in part:
                call = part["functionCall"]
                if "thoughtSignature" in part:
                    self._call_signatures[prior_calls] = str(part["thoughtSignature"])
                return {
                    "type": "tool_call",
                    "name": call["name"],
                    "arguments": call.get("args") or {},
                }

        text_parts = [p["text"] for p in parts if "text" in p]
        answer = "\n".join(text_parts).strip() or "Listo."
        return {"type": "final_answer", "content": answer}
