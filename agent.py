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
    "Suelen incluir moneda ('soles', 'S/', '$') o verbos de gasto ('gasté', 'pagué', 'compré'). "
    "Abreviaturas personales: 'h' sola significa 'Hostal' (categoría 'Alojamiento').\n"
    "2. CALENDARIO / PLANES: Suelen incluir fecha (ej. '24 de diciembre', '30 de julio', 'mañana') "
    "y/o horario (ej. 'de 4 a 7pm', 'de 4pm a 10pm', 'a las 10am'). "
    "Los planes, citas, salidas o exámenes son SIEMPRE hoy o a futuro, NUNCA en el pasado "
    "(si la fecha indicada ya pasó este año, agenda para el año siguiente).\n"
    "3. DUDA / AMBIGÜEDAD: Si el mensaje no deja claro si se trata de un gasto o de un plan "
    "para el calendario, NO adivines ni guardes todavía: pregunta brevemente al usuario "
    "si desea anotarlo como gasto o como plan en su calendario."
)


class ExpenseAgent:
    """Ejecuta el ciclo Pensar -> Actuar -> Observar hasta producir una respuesta."""

    def __init__(
        self,
        llm: LLMClient,
        tools: dict[str, ToolSpec],
        max_steps: int = 5,
        max_history: int = 30,
        verbose: bool = True,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.max_history = max_history
        self.verbose = verbose
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    def _trim_history(self) -> None:
        """Mantiene el system prompt y los últimos mensajes para acotar el contexto."""
        if self.max_history > 0 and len(self.messages) > self.max_history + 1:
            self.messages = [self.messages[0], *self.messages[-self.max_history :]]

    def handle_message(self, user_text: str) -> str:
        """Procesa un mensaje entrante (como si llegara desde WhatsApp)."""
        self.messages.append({"role": "user", "content": user_text})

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

                self.messages.append(
                    {
                        "role": "assistant",
                        "content": f"CALL {tool_name} {json.dumps(tool_args, ensure_ascii=False)}",
                    }
                )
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

        fallback = "Alcanzé el límite de pasos sin poder completar tu solicitud."
        self.messages.append({"role": "assistant", "content": fallback})
        return fallback

    def _execute_tool(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        spec = self.tools.get(tool_name)
        if spec is None:
            return {"ok": False, "mensaje": f"Herramienta desconocida: {tool_name}"}
        try:
            return spec.handler(**args)
        except Exception as exc:
            return {"ok": False, "mensaje": f"Error al ejecutar {tool_name}: {exc}"}
