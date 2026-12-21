"""Núcleo del agente: bucle de razonamiento, memoria y ejecución de herramientas."""

from __future__ import annotations

import json
from typing import Any

from llm_mock import LLMClient
from tools import ToolSpec


SYSTEM_PROMPT = (
    "Eres un asistente personal inteligente para finanzas y calendario/agenda. "
    "Reglas clave del usuario:\n"
    "1. GASTOS: Por defecto se registran con la fecha de HOY, salvo que indique una fecha pasada "
    "(ej. 'ayer gasté 40 h', 'el 28 gasté en comida'). Un gasto nunca es en el futuro. "
    "Abreviaturas personales: 'h' sola significa 'Hostal' (categoría 'Alojamiento').\n"
    "2. INGRESOS / APORTES: Si el usuario dice 'ingreso', 'aporte', 'deposité', 'puse 300 soles al fondo', "
    "usa la herramienta `registrar_ingreso` para sumarlo al fondo disponible.\n"
    "3. CALENDARIO / PLANES: Suelen incluir fecha (ej. '24 de diciembre', '30 de julio', 'mañana') "
    "y/o horario (ej. 'de 4 a 7pm', 'de 4pm a 10pm', 'a las 10am'). "
    "Los planes, citas, salidas o exámenes son SIEMPRE hoy o a futuro, NUNCA en el pasado "
    "(si la fecha indicada ya pasó este año, agenda para el año siguiente).\n"
    "4. DUDA / AMBIGÜEDAD: Si el mensaje no deja claro si se trata de un gasto o de un plan "
    "para el calendario, NO adivines ni guardes todavía: pregunta brevemente al usuario "
    "si desea anotarlo como gasto o como plan en su calendario."
)

PARTNER_SYSTEM_PROMPT = (
    "Eres el asistente financiero de la CUENTA DE PAREJA (fondo conjunto de gastos e ingresos). "
    "Esta cuenta NO usa calendario: aquí solo se registran gastos, ingresos/aportes y presupuesto de pareja.\n"
    "Reglas clave:\n"
    "1. GASTOS DE PAREJA: Por defecto con la fecha de HOY, salvo que indique una fecha pasada ('ayer', 'el 28'). "
    "Abreviatura: 'h' sola significa 'Hostal' (categoría 'Alojamiento'), ej. '40 h' = gasto de 40 soles en Hostal.\n"
    "2. INGRESOS / APORTES: Si dice 'ingreso', 'aporte', 'pusimos 300', usa `registrar_ingreso` para sumarlo al fondo de pareja.\n"
    "3. Nunca mezcles ni menciones cuentas personales externas."
)


def build_system_prompt(cuenta: str = "personal", has_calendar: bool = True) -> str:
    if cuenta == "pareja" or not has_calendar:
        return PARTNER_SYSTEM_PROMPT
    return SYSTEM_PROMPT


class ExpenseAgent:
    """Ejecuta el ciclo Pensar -> Actuar -> Observar hasta producir una respuesta."""

    def __init__(
        self,
        llm: LLMClient,
        tools: dict[str, ToolSpec],
        max_steps: int = 4,
        max_history: int = 20,
        verbose: bool = True,
        system_prompt: str | None = None,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.max_history = max_history
        self.verbose = verbose
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt or SYSTEM_PROMPT}
        ]

    def _trim_history(self) -> None:
        """Mantiene el system prompt y los últimos mensajes para acotar el contexto."""
        if self.max_history > 0 and len(self.messages) > self.max_history + 1:
            self.messages = [self.messages[0], *self.messages[-self.max_history :]]

    def handle_message(self, user_text: str) -> str:
        """Procesa un mensaje entrante ejecutando el ciclo Pensar -> Actuar -> Observar."""
        snapshot_len = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})

        try:
            for step in range(1, self.max_steps + 1):
                decision = self.llm.decide(self.messages, self.tools)

                if decision["type"] == "final_answer":
                    reply = decision["content"]
                    self.messages.append({"role": "assistant", "content": reply})
                    self._trim_history()
                    return reply

                if decision["type"] == "tool_call":
                    tool_name = decision["name"]
                    tool_args = decision.get("arguments", {})
                    if self.verbose:
                        print(f"  [Agente paso {step}] -> tool_call: {tool_name}({tool_args})")

                    call_msg: dict[str, Any] = {
                        "role": "assistant",
                        "content": f"CALL {tool_name} {json.dumps(tool_args, ensure_ascii=False)}",
                    }
                    if decision.get("thought_signature"):
                        call_msg["thought_signature"] = str(decision["thought_signature"])
                    self.messages.append(call_msg)

                    observation = self._execute_tool(tool_name, tool_args)
                    if self.verbose:
                        print(f"  [Agente paso {step}] <- observacion: {observation}")

                    self.messages.append(
                        {
                            "role": "tool",
                            "name": tool_name,
                            "content": json.dumps(observation, ensure_ascii=False),
                        }
                    )
                    continue

                raise ValueError(f"Tipo de decisión desconocida: {decision}")
        except Exception:
            # Evita dejar mensajes CALL/tool huérfanos en memoria si ocurre un fallo externo.
            del self.messages[snapshot_len:]
            raise

        fallback = "Alcanzé el límite de pasos sin poder completar tu solicitud."
        self.messages.append({"role": "assistant", "content": fallback})
        self._trim_history()
        return fallback

    def _execute_tool(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        spec = self.tools.get(tool_name)
        if spec is None:
            return {"ok": False, "mensaje": f"Herramienta desconocida: {tool_name}"}
        try:
            return spec.handler(**args)
        except Exception as exc:
            return {"ok": False, "mensaje": f"Error al ejecutar {tool_name}: {exc}"}
