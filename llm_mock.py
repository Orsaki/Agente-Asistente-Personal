"""Simulador de LLM sin API para entender la arquitectura del agente.

Reemplazar esta clase por una llamada real a Gemini, OpenAI u Ollama no
requiere modificar ni el bucle del agente ni las herramientas.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any, Protocol

from tools import ToolSpec


class LLMClient(Protocol):
    """Contrato común para cualquier cerebro (simulado o API real)."""

    def decide(
        self, messages: list[dict[str, Any]], tools: dict[str, ToolSpec]
    ) -> dict[str, Any]:
        """Devuelve {'type': 'tool_call', ...} o {'type': 'final_answer', 'content': ...}."""


CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Alimentación": (
        "almuerzo",
        "cena",
        "desayuno",
        "comida",
        "cafe",
        "café",
        "menu",
        "menú",
        "pollo",
        "pizza",
        "supermercado",
        "mercado",
        "pan",
    ),
    "Transporte": (
        "taxi",
        "uber",
        "indriver",
        "bus",
        "combi",
        "pasaje",
        "metro",
        "tren",
        "gasolina",
        "peaje",
    ),
    "Servicios": (
        "luz",
        "agua",
        "internet",
        "celular",
        "telefono",
        "teléfono",
        "gas",
        "alquiler",
        "renta",
    ),
    "Ocio": ("cine", "netflix", "spotify", "juego", "salida", "bar", "concierto"),
    "Alojamiento": ("hostal", "hotel", "hospedaje", "airbnb", "h"),
    "Salud": ("farmacia", "pastilla", "medicina", "medico", "médico", "consulta"),
}

DESCRIPTION_ALIASES: dict[str, str] = {
    "h": "Hostal",
}

CLARIFICATION_MARKER = "¿Lo anoto como **gasto** o como **plan en tu calendario**?"

CURRENCY_ALIASES: dict[str, str] = {
    "soles": "PEN",
    "sol": "PEN",
    "s/": "PEN",
    "pen": "PEN",
    "dolares": "USD",
    "dólares": "USD",
    "dolar": "USD",
    "dólar": "USD",
    "usd": "USD",
    "$": "USD",
    "euros": "EUR",
    "euro": "EUR",
    "eur": "EUR",
}

CURRENCY_SYMBOLS: dict[str, str] = {"PEN": "S/", "USD": "$", "EUR": "€"}

WEEKDAYS_ES: dict[str, int] = {
    "lunes": 0,
    "martes": 1,
    "miercoles": 2,
    "miércoles": 2,
    "jueves": 3,
    "viernes": 4,
    "sabado": 5,
    "sábado": 5,
    "domingo": 6,
}

MONTHS_ES: dict[str, int] = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "setiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
}


def _format_money(amount: str | float, currency: str) -> str:
    symbol = CURRENCY_SYMBOLS.get(currency, currency)
    return f"{symbol} {float(amount):.2f}"


def _format_budget_line(b: dict[str, Any] | None) -> str:
    if not b:
        return ""
    cur = b["moneda"]
    used = _format_money(b["gastado"], cur)
    limit = _format_money(b["presupuesto"], cur)
    rem = float(b["restante"])
    pct = b["porcentaje_usado"]
    if rem >= 0:
        return (
            f"Presupuesto ({b['mes']}): llevas {used} de {limit} "
            f"({pct}%) · Te quedan {_format_money(rem, cur)}."
        )
    return (
        f"⚠️ Presupuesto excedido ({b['mes']}): llevas {used} de {limit} "
        f"({pct}%) · Te pasaste por {_format_money(abs(rem), cur)}."
    )


class RuleBasedMockLLM:
    """Simulador automático basado en reglas simples de lenguaje natural."""

    def decide(
        self, messages: list[dict[str, Any]], tools: dict[str, ToolSpec]
    ) -> dict[str, Any]:
        last_msg = messages[-1]

        # Si el último mensaje es el resultado de una herramienta, redactamos la respuesta final.
        if last_msg["role"] == "tool":
            return {
                "type": "final_answer",
                "content": self._format_tool_observation(last_msg),
            }

        user_text = last_msg["content"].strip()
        lower = user_text.lower()
        has_calendar = "agendar_evento" in tools

        # Si el turno anterior fue una pregunta de aclaración ("¿gasto o plan?"), resolvemos con el mensaje previo.
        pending_text = self._get_pending_clarification_text(messages)
        if pending_text is not None:
            if any(w in lower for w in ("gasto", "dinero", "plata", "compra", "sheet")):
                parsed_exp = self._parse_expense_message(pending_text, require_signal=False)
                if parsed_exp is not None:
                    return {"type": "tool_call", "name": "registrar_gasto", "arguments": parsed_exp}
                return {
                    "type": "final_answer",
                    "content": "No encontré el monto del gasto. Escríbelo con el monto, ej: '40 soles h'.",
                }
            if has_calendar and any(
                w in lower for w in ("plan", "calendario", "calendar", "agenda", "cita", "salida", "evento")
            ):
                parsed_ev = self._parse_calendar_event(pending_text, pending_text.lower(), force=True)
                if parsed_ev is not None:
                    return {"type": "tool_call", "name": "agendar_evento", "arguments": parsed_ev}
            if any(w in lower for w in ("cancelar", "nada", "olvida", "no")):
                return {"type": "final_answer", "content": "Entendido, no anoté nada."}

        if any(w in lower for w in ("borra", "elimina", "deshaz", "cancela", "equivoque", "equivoqué")):
            if has_calendar and any(w in lower for w in ("evento", "examen", "cita", "agenda", "calendario", "plan", "salida")):
                return {"type": "tool_call", "name": "eliminar_evento", "arguments": {}}
            return {"type": "tool_call", "name": "eliminar_ultimo_gasto", "arguments": {}}

        # Consultas de presupuesto / cuánto saldo queda
        if "definir_presupuesto" in tools:
            budget_set = self._parse_budget_set(user_text, lower)
            if budget_set is not None:
                return {"type": "tool_call", "name": "definir_presupuesto", "arguments": budget_set}

        # Registro de ingresos / aportes
        if "registrar_ingreso" in tools:
            parsed_income = self._parse_income_message(user_text, lower)
            if parsed_income is not None:
                return {"type": "tool_call", "name": "registrar_ingreso", "arguments": parsed_income}

        if "consultar_presupuesto" in tools and any(
            p in lower for p in ("cuanto me queda", "cuánto me queda", "saldo", "mi presupuesto", "presupuesto actual")
        ):
            return {"type": "tool_call", "name": "consultar_presupuesto", "arguments": {}}

        # Consultas de agenda / calendario
        if has_calendar and any(
            p in lower
            for p in (
                "que tengo",
                "qué tengo",
                "ver agenda",
                "mi agenda",
                "consultar agenda",
                "mis examenes",
                "mis exámenes",
                "proximos examenes",
                "próximos exámenes",
                "proximos eventos",
                "próximos eventos",
                "que planes",
                "qué planes",
                "calendario",
            )
        ) and not any(w in lower for w in ("agendar", "ponme", "anota examen", "crea")):
            return {"type": "tool_call", "name": "consultar_agenda", "arguments": {}}

        if any(w in lower for w in ("resumen", "cuanto", "cuánto", "total", "llevo")):
            category = self._detect_category(lower)
            args = {"categoria": category} if category else {}
            return {"type": "tool_call", "name": "resumen_gastos", "arguments": args}

        if any(w in lower for w in ("lista", "muestra", "ver gastos", "ultimos", "últimos", "historial")):
            category = self._detect_category(lower)
            args = {"categoria": category} if category else {}
            return {"type": "tool_call", "name": "consultar_gastos", "arguments": args}

        # Clasificación clara entre gasto, plan de calendario o mensaje ambiguo
        expense_signal = self._has_expense_signal(lower)
        calendar_signal = has_calendar and self._has_calendar_signal(lower)

        # Si el usuario escribió explícitamente un verbo de gasto con fecha ("el 15 de nov gasté 40")
        # sin mencionar horario ni verbo de calendario, es claramente un gasto pasado.
        if expense_signal and calendar_signal:
            has_explicit_time_or_cal_verb = bool(
                re.search(
                    r"\b(agenda|agendar|ponme|recordatorio|examen|cita|reunion|reunión|clase)\b",
                    lower,
                )
                or re.search(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|\b\d{1,2}:\d{2}\b", lower)
            )
            if not has_explicit_time_or_cal_verb:
                calendar_signal = False

        if expense_signal and not calendar_signal:
            parsed = self._parse_expense_message(user_text, require_signal=False)
            if parsed is not None:
                return {"type": "tool_call", "name": "registrar_gasto", "arguments": parsed}

        if calendar_signal and not expense_signal:
            parsed_event = self._parse_calendar_event(user_text, lower, force=True)
            if parsed_event is not None:
                return {"type": "tool_call", "name": "agendar_evento", "arguments": parsed_event}

        # Si hay duda (ambas señales a la vez, o tiene números/palabras sin dejar claro si es gasto o plan)
        if has_calendar and (
            (expense_signal and calendar_signal)
            or re.search(r"\d", user_text)
        ):
            return {
                "type": "final_answer",
                "content": (
                    f"No me quedó claro a qué te refieres con: \"{user_text}\".\n"
                    f"{CLARIFICATION_MARKER}\n"
                    "Respóndeme simplemente 'gasto' o 'plan'."
                ),
            }

        # Compatibilidad si el agente corre sin herramientas de calendario
        if not has_calendar:
            parsed = self._parse_expense_message(user_text, require_signal=False)
            if parsed is not None:
                return {"type": "tool_call", "name": "registrar_gasto", "arguments": parsed}

        return {
            "type": "final_answer",
            "content": (
                "No entendí tu solicitud. Prueba con algo como:\n"
                "• 'mi presupuesto es 800 soles'\n"
                "• '30 soles en comida' o 'ayer gasté 40 h'\n"
                "• '¿cuánto me queda?' o '¿cuánto llevo gastado?'\n"
                "• 'salida con Silvia el 29 de diciembre de 4 a 10pm'\n"
                "• '¿qué tengo en mi agenda?'"
            ),
        }

    def _detect_currency(self, text_lower: str) -> str:
        for token, code in CURRENCY_ALIASES.items():
            if token.isalpha():
                if re.search(rf"\b{re.escape(token)}\b", text_lower):
                    return code
            elif token in text_lower:
                return code
        return "PEN"

    def _detect_category(self, text_lower: str) -> str | None:
        for category, keywords in CATEGORY_KEYWORDS.items():
            if re.search(rf"\b{re.escape(category.lower())}\b", text_lower):
                return category
            if any(re.search(rf"\b{re.escape(k)}\b", text_lower) for k in keywords):
                return category
        return None

    def _get_pending_clarification_text(
        self, messages: list[dict[str, Any]]
    ) -> str | None:
        if len(messages) >= 3:
            prev_assistant = messages[-2]
            prev_user = messages[-3]
            if (
                prev_assistant.get("role") == "assistant"
                and CLARIFICATION_MARKER in str(prev_assistant.get("content", ""))
                and prev_user.get("role") == "user"
            ):
                return str(prev_user.get("content", "")).strip()
        return None

    def _has_expense_signal(self, text_lower: str) -> bool:
        has_verb = bool(
            re.search(
                r"\b(gaste|gasté|pague|pagué|compre|compré|costo|costó|me\s+costo|me\s+costó|gasto)\b",
                text_lower,
            )
        )
        has_currency = any(
            (re.search(rf"\b{re.escape(tok)}\b", text_lower) if tok.isalpha() else tok in text_lower)
            for tok in CURRENCY_ALIASES
        )
        return has_verb or has_currency

    def _has_calendar_signal(self, text_lower: str) -> bool:
        month_pattern = (
            r"\b\d{1,2}\s+de\s+(" + "|".join(MONTHS_ES.keys()) + r")\b"
        )
        has_time = bool(
            re.search(
                r"\bde\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s+a\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b",
                text_lower,
            )
            or re.search(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b", text_lower)
            or re.search(r"\ba\s+las\s+\d{1,2}(?::\d{2})?\b", text_lower)
            or re.search(r"\b\d{1,2}:\d{2}\b", text_lower)
        )
        has_month_date = bool(re.search(month_pattern, text_lower))
        has_cal_word = bool(
            re.search(
                r"\b(agenda|agendar|examen|parcial|final|entrega|exposicion|exposición|ponme|recordatorio|cita|salida|reunion|reunión|clase|cumpleaños|cumpleanos|plan)\b",
                text_lower,
            )
        )
        return has_time or has_month_date or has_cal_word

    def _resolve_past_day_of_month(self, day_num: int, today: date) -> date | None:
        """Resuelve 'el 28' para gastos: mismo mes si <= hoy, si no mes anterior."""
        if not 1 <= day_num <= 31:
            return None
        year, month = today.year, today.month
        if day_num <= today.day:
            try:
                return date(year, month, day_num)
            except ValueError:
                return None
        month -= 1
        if month == 0:
            month = 12
            year -= 1
        while day_num >= 28:
            try:
                return date(year, month, day_num)
            except ValueError:
                day_num -= 1
        return None

    def _resolve_future_day_of_month(self, day_num: int, today: date) -> date | None:
        """Resuelve 'el 29' para calendario: mismo mes si >= hoy, si no mes siguiente."""
        if not 1 <= day_num <= 31:
            return None
        year, month = today.year, today.month
        if day_num >= today.day:
            try:
                return date(year, month, day_num)
            except ValueError:
                pass
        month += 1
        if month == 13:
            month = 1
            year += 1
        while day_num >= 28:
            try:
                return date(year, month, day_num)
            except ValueError:
                day_num -= 1
        return None

    def _extract_past_expense_date(self, text: str) -> tuple[str, str]:
        """Extrae una fecha de hoy o pasada y devuelve (fecha_iso, texto_sin_fecha)."""
        today = date.today()
        lower = text.lower()
        stripped = text

        iso_m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", stripped)
        if iso_m:
            try:
                d = date.fromisoformat(iso_m.group(1))
                stripped = stripped[: iso_m.start()] + " " + stripped[iso_m.end() :]
                return d.isoformat(), stripped
            except ValueError:
                pass

        month_pattern = (
            r"\b(?:el\s+)?(\d{1,2})\s+de\s+("
            + "|".join(MONTHS_ES.keys())
            + r")(?:\s+(?:de|del)\s+(\d{4}))?\b"
        )
        month_m = re.search(month_pattern, stripped, flags=re.IGNORECASE)
        if month_m:
            day_i = int(month_m.group(1))
            month_i = MONTHS_ES[month_m.group(2).lower()]
            year_i = int(month_m.group(3)) if month_m.group(3) else today.year
            try:
                cand = date(year_i, month_i, day_i)
                if not month_m.group(3) and cand > today:
                    cand = date(year_i - 1, month_i, day_i)
                stripped = stripped[: month_m.start()] + " " + stripped[month_m.end() :]
                return cand.isoformat(), stripped
            except ValueError:
                pass

        if "anteayer" in lower:
            stripped = re.sub(r"\banteayer\b", " ", stripped, flags=re.IGNORECASE)
            return (today - timedelta(days=2)).isoformat(), stripped

        if "ayer" in lower:
            stripped = re.sub(r"\bayer\b", " ", stripped, flags=re.IGNORECASE)
            return (today - timedelta(days=1)).isoformat(), stripped

        day_m = re.search(r"\bel\s+(\d{1,2})\b", stripped, flags=re.IGNORECASE)
        if day_m:
            resolved = self._resolve_past_day_of_month(int(day_m.group(1)), today)
            if resolved is not None:
                stripped = stripped[: day_m.start()] + " " + stripped[day_m.end() :]
                return resolved.isoformat(), stripped

        return today.isoformat(), stripped

    def _parse_expense_message(
        self, text: str, require_signal: bool = True
    ) -> dict[str, Any] | None:
        lower = text.lower()
        if require_signal and not self._has_expense_signal(lower):
            return None

        expense_date, text_without_date = self._extract_past_expense_date(text)
        match = re.search(r"(\d+(?:[.,]\d+)?)", text_without_date)
        if not match:
            return None

        amount = float(match.group(1).replace(",", "."))
        currency = self._detect_currency(lower)
        description = self._extract_description(text_without_date, match.group(0))
        category = self._detect_category(text_without_date.lower()) or self._detect_category(description.lower()) or "Otros"

        return {
            "monto": amount,
            "descripcion": description,
            "categoria": category,
            "moneda": currency,
            "fecha": expense_date,
        }

    def _extract_description(self, text: str, number_str: str) -> str:
        # Limpia verbos introductorios, el monto y palabras de moneda para aislar el concepto.
        cleaned = text.replace(number_str, " ", 1)
        remove_patterns = [
            r"\b(hola|ayer|anteayer|hoy|gaste|gasté|pague|pagué|compre|compré|anota|registra|me\s+costo|me\s+costó|costo|costó)\b",
            r"\b(soles|sol|pen|dolares|dólares|dolar|dólar|usd|euros|euro|eur)\b",
            r"s/",
            r"\$",
            r"\b(en|de|por|un|una|el|la|los|las)\b",
        ]
        for pattern in remove_patterns:
            cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,!?-")
        if not cleaned:
            return "Gasto general"
        alias = DESCRIPTION_ALIASES.get(cleaned.lower())
        if alias:
            return alias
        return cleaned[0].upper() + cleaned[1:]

    def _parse_budget_set(self, text: str, lower: str) -> dict[str, Any] | None:
        is_budget_intent = "presupuesto" in lower or any(
            p in lower
            for p in (
                "tengo para gastar",
                "tengo este mes",
                "monto inicial",
                "tope mensual",
                "limite de gasto",
                "límite de gasto",
            )
        )
        if not is_budget_intent:
            return None
        match = re.search(r"(\d+(?:[.,]\d+)?)", text)
        if not match:
            return None
        amount = float(match.group(1).replace(",", "."))
        return {"monto": amount, "moneda": self._detect_currency(lower)}

    def _parse_income_message(self, text: str, lower: str) -> dict[str, Any] | None:
        income_triggers = (
            "ingreso",
            "ingrese",
            "ingresé",
            "aporte",
            "aporte de",
            "aportamos",
            "deposito",
            "depósito",
            "deposite",
            "deposité",
            "puse al fondo",
            "pusimos",
            "recibi",
            "recibí",
            "me pagaron",
            "sueldo",
        )
        if not any(t in lower for t in income_triggers):
            return None
        income_date, text_without_date = self._extract_past_expense_date(text)
        match = re.search(r"(\d+(?:[.,]\d+)?)", text_without_date)
        if not match:
            return None
        amount = float(match.group(1).replace(",", "."))
        currency = self._detect_currency(lower)
        cleaned = text_without_date.replace(match.group(0), " ", 1)
        cleaned = re.sub(
            r"\b(soles|sol|pen|dolares|dólares|usd|euros|eur)\b|s/|\$",
            " ",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,!?-")
        desc = cleaned[0].upper() + cleaned[1:] if cleaned else "Ingreso"
        return {
            "monto": amount,
            "descripcion": desc,
            "moneda": currency,
            "fecha": income_date,
        }

    def _parse_calendar_event(
        self, text: str, lower: str, force: bool = False
    ) -> dict[str, Any] | None:
        if not force and self._has_expense_signal(lower):
            return None

        month_pattern = (
            r"\b(?:el\s+)?(\d{1,2})\s+de\s+("
            + "|".join(MONTHS_ES.keys())
            + r")(?:\s+(?:de|del)\s+(\d{4}))?\b"
        )
        month_m = re.search(month_pattern, lower)

        if not force and not self._has_calendar_signal(lower):
            return None

        today = date.today()
        event_date: date | None = None

        iso_m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", lower)
        dmy_m = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b", lower)
        day_only_m = re.search(r"\bel\s+(\d{1,2})\b", lower)
        if iso_m:
            try:
                event_date = date.fromisoformat(iso_m.group(1))
            except ValueError:
                event_date = None
        elif dmy_m:
            day_i, month_i = int(dmy_m.group(1)), int(dmy_m.group(2))
            year_i = int(dmy_m.group(3)) if dmy_m.group(3) else today.year
            try:
                cand = date(year_i, month_i, day_i)
                if not dmy_m.group(3) and cand < today:
                    cand = date(year_i + 1, month_i, day_i)
                event_date = cand
            except ValueError:
                event_date = None
        elif month_m:
            day_i = int(month_m.group(1))
            month_i = MONTHS_ES[month_m.group(2)]
            year_i = int(month_m.group(3)) if month_m.group(3) else today.year
            try:
                candidate = date(year_i, month_i, day_i)
                if not month_m.group(3) and candidate < today:
                    candidate = date(year_i + 1, month_i, day_i)
                event_date = candidate
            except ValueError:
                event_date = None
        elif "pasado mañana" in lower or "pasado manana" in lower:
            event_date = today + timedelta(days=2)
        elif "mañana" in lower or "manana" in lower:
            event_date = today + timedelta(days=1)
        elif "hoy" in lower:
            event_date = today
        else:
            for wd_name, wd_idx in WEEKDAYS_ES.items():
                if re.search(rf"\b{re.escape(wd_name)}\b", lower):
                    days_ahead = (wd_idx - today.weekday()) % 7
                    if days_ahead == 0:
                        days_ahead = 7
                    event_date = today + timedelta(days=days_ahead)
                    break
            if event_date is None and day_only_m:
                event_date = self._resolve_future_day_of_month(
                    int(day_only_m.group(1)), today
                )

        if event_date is None:
            event_date = today
        elif event_date < today:
            # Regla del usuario: los planes en calendario son hoy o a futuro, nunca en el pasado.
            event_date = today

        def _to_minutes(hh_str: str, mm_str: str | None, ampm: str | None) -> int | None:
            hh = int(hh_str)
            mm = int(mm_str or 0)
            if ampm == "pm" and hh < 12:
                hh += 12
            elif ampm == "am" and hh == 12:
                hh = 0
            if 0 <= hh <= 23 and 0 <= mm <= 59:
                return hh * 60 + mm
            return None

        hora = ""
        duracion_minutos = 60

        range_m = re.search(
            r"\bde\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s+a\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b",
            lower,
        )
        if range_m:
            end_ampm = range_m.group(6)
            start_ampm = range_m.group(3)
            if not start_ampm and end_ampm:
                if end_ampm == "pm" and int(range_m.group(1)) > int(range_m.group(4)):
                    start_ampm = "am"
                else:
                    start_ampm = end_ampm
            start_min = _to_minutes(range_m.group(1), range_m.group(2), start_ampm)
            end_min = _to_minutes(range_m.group(4), range_m.group(5), end_ampm)
            if start_min is not None:
                hora = f"{start_min // 60:02d}:{start_min % 60:02d}"
                if end_min is not None and end_min > start_min:
                    duracion_minutos = end_min - start_min
        else:
            explicit_time = re.search(
                r"(?:a\s+las\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm)?|\b(\d{1,2}):(\d{2})\s*(am|pm)?|\b(\d{1,2})\s*(am|pm)\b)",
                lower,
            )
            if explicit_time:
                if explicit_time.group(1):
                    mins = _to_minutes(explicit_time.group(1), explicit_time.group(2), explicit_time.group(3))
                elif explicit_time.group(4):
                    mins = _to_minutes(explicit_time.group(4), explicit_time.group(5), explicit_time.group(6))
                else:
                    mins = _to_minutes(explicit_time.group(7), None, explicit_time.group(8))
                if mins is not None:
                    hora = f"{mins // 60:02d}:{mins % 60:02d}"

        categoria = (
            "Examen"
            if any(k in lower for k in ("examen", "parcial", "final"))
            else "Estudio"
            if any(k in lower for k in ("entrega", "exposicion", "exposición", "tarea"))
            else "Personal"
            if any(k in lower for k in ("salida", "cumpleaños", "cumpleanos", "cita", "plan"))
            else "General"
        )

        title = text
        cleanup_patterns = [
            r"\b(agendar|agenda|ponme|anota|crea|programa|recuerdame|recuérdame)\b",
            r"\b(un|una|el|la)\s+(evento|recordatorio|plan)\b",
            r"\b\d{4}-\d{2}-\d{2}\b",
            r"\b\d{1,2}/\d{1,2}(?:/\d{4})?\b",
            month_pattern,
            r"\bel\s+\d{1,2}\b",
            r"\b(pasado\s+mañana|pasado\s+manana|mañana|manana|hoy)\b",
            r"\b(el\s+)?(lunes|martes|miércoles|miercoles|jueves|viernes|sábado|sabado|domingo)\b",
            r"\bde\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\s+a\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b",
            r"\ba\s+las\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?\b",
            r"\b\d{1,2}:\d{2}\s*(?:am|pm)?\b",
            r"\b\d{1,2}\s*(?:am|pm)\b",
        ]
        for pat in cleanup_patterns:
            title = re.sub(pat, " ", title, flags=re.IGNORECASE)
        title = re.sub(r"\s+", " ", title).strip(" .,!?-")
        title = re.sub(r"^(un|una|el|la|para|en)\s+", "", title, flags=re.IGNORECASE).strip()
        if not title:
            title = "Examen" if categoria == "Examen" else "Evento"
        else:
            title = title[0].upper() + title[1:]

        return {
            "titulo": title,
            "fecha": event_date.isoformat(),
            "hora": hora,
            "duracion_minutos": duracion_minutos,
            "categoria": categoria,
        }

    def _format_tool_observation(self, tool_msg: dict[str, Any]) -> str:
        name = tool_msg["name"]
        result = json.loads(tool_msg["content"])

        if not result.get("ok"):
            return result.get("mensaje", "No se pudo completar la operación.")

        if name == "registrar_gasto":
            g = result["gasto_registrado"]
            resumen = result["resumen_actual"]
            totales = resumen["totales_por_moneda"]
            total_str = ", ".join(_format_money(v, k) for k, v in totales.items())
            budget_line = _format_budget_line(resumen.get("estado_presupuesto"))
            base = (
                f"Anotado: {_format_money(g['monto'], g['moneda'])} en "
                f"{g['categoria']} ({g['descripcion']}) [{g['fecha']}].\n"
                f"Total acumulado: {total_str}."
            )
            return f"{base}\n{budget_line}" if budget_line else base

        if name == "registrar_ingreso":
            inc = result["ingreso_registrado"]
            resumen = result["resumen_actual"]
            budget_line = _format_budget_line(resumen.get("estado_presupuesto"))
            base = (
                f"Ingreso sumado: +{_format_money(inc['monto'], inc['moneda'])} "
                f"({inc['descripcion']}) [{inc['fecha']}]."
            )
            return f"{base}\n{budget_line}" if budget_line else base

        if name == "resumen_gastos":
            budget_line = _format_budget_line(result.get("estado_presupuesto"))
            if result["cantidad"] == 0:
                msg = "Aún no tienes gastos registrados con ese filtro."
                return f"{msg}\n{budget_line}" if budget_line else msg
            monedas = ", ".join(
                _format_money(v, k) for k, v in result["totales_por_moneda"].items()
            )
            cats = "\n".join(
                f"  - {cat}: {val:.2f}" for cat, val in result["totales_por_categoria"].items()
            )
            base = (
                f"Llevas {result['cantidad']} gasto(s) por un total de {monedas}.\n"
                f"Por categoría:\n{cats}"
            )
            return f"{base}\n{budget_line}" if budget_line else base

        if name in ("definir_presupuesto", "consultar_presupuesto"):
            return _format_budget_line(result.get("estado_presupuesto"))

        if name == "agendar_evento":
            ev = result["evento_agendado"]
            when = f"{ev['fecha']} a las {ev['hora']}" if ev.get("hora") else f"{ev['fecha']} (todo el día)"
            return f"📅 Agendado: {ev['titulo']} [{ev.get('categoria', 'General')}] para el {when}."

        if name == "consultar_agenda":
            eventos = result.get("eventos") or []
            if not eventos:
                return "No tienes exámenes ni eventos próximos en tu agenda."
            lines = [
                f"• {e['fecha']}"
                + (f" {e['hora']}" if e.get("hora") else "")
                + f" — {e['titulo']} ({e.get('categoria', 'General')})"
                for e in eventos
            ]
            return "📅 Próximos eventos en tu agenda:\n" + "\n".join(lines)

        if name == "eliminar_evento":
            ev = result["evento_eliminado"]
            return f"Listo, eliminé de tu agenda: {ev['titulo']} ({ev['fecha']})."

        if name == "consultar_gastos":
            gastos = result["gastos"]
            if not gastos:
                return "No encontré gastos registrados."
            lines = [
                f"• #{g['id']} [{g['fecha']}] {g['descripcion']} ({g['categoria']}): "
                f"{_format_money(g['monto'], g['moneda'])}"
                for g in gastos
            ]
            return "Últimos gastos:\n" + "\n".join(lines)

        if name == "eliminar_ultimo_gasto":
            g = result["gasto_eliminado"]
            return (
                f"Listo, eliminé el último gasto (#{g['id']}: "
                f"{g['descripcion']} por {_format_money(g['monto'], g['moneda'])})."
            )

        return json.dumps(result, ensure_ascii=False)


class InteractiveHumanMockLLM:
    """Modo educativo 'Sé tú el LLM': muestra el contexto y te deja decidir la acción."""

    def decide(
        self, messages: list[dict[str, Any]], tools: dict[str, ToolSpec]
    ) -> dict[str, Any]:
        print("\n" + "=" * 60)
        print("[SIMULADOR INTERACTIVO - ERES EL LLM]")
        print("Herramientas disponibles:")
        for idx, spec in enumerate(tools.values(), start=1):
            print(f"  {idx}. {spec.name}({', '.join(spec.parameters.keys())}) - {spec.description}")

        print("\nÚltimos mensajes en memoria:")
        for msg in messages[-4:]:
            role = msg["role"].upper()
            content = msg["content"]
            print(f"  [{role}] {content}")

        print("\nElige acción:")
        print("  1) Llamar una herramienta (tool_call)")
        print("  2) Responder al usuario (final_answer)")
        choice = input("Opción [1/2]: ").strip()

        if choice == "1":
            tool_name = input("Nombre de la herramienta: ").strip()
            raw_args = input("Argumentos en JSON (ej. {\"monto\": 30, \"descripcion\": \"taxi\"} o vacío {}): ").strip()
            args = json.loads(raw_args) if raw_args else {}
            return {"type": "tool_call", "name": tool_name, "arguments": args}

        answer = input("Respuesta final para el usuario: ").strip()
        return {"type": "final_answer", "content": answer}
