"""Pruebas unitarias para el agente controlador de gastos."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException, Response

from agent import ExpenseAgent
from calendar_tools import CALENDAR_SCOPES, GoogleCalendarRepository, LocalCalendarRepository
from llm_gemini import DailyQuotaExceededError, DailyQuotaTracker, GeminiLLMClient
from llm_mock import RuleBasedMockLLM
from server import (
    BudgetUpdateRequest,
    ChatRequest,
    LoginRequest,
    RecordCreateRequest,
    SESSION_COOKIE_NAME,
    create_app,
)
from sheets_repo import GoogleSheetsRepository, SHEETS_ONLY_SCOPES
from tools import CSV_HEADERS, ExpenseRepository, build_tool_registry


class _FakeWorksheet:
    """Simula un worksheet de gspread en memoria para pruebas unitarias."""

    def __init__(self, initial_rows: list[list[str]] | None = None) -> None:
        self.rows: list[list[str]] = [list(r) for r in (initial_rows or [])]

    def get_all_values(self) -> list[list[str]]:
        return [list(r) for r in self.rows]

    def append_row(
        self, values: list[str], value_input_option: str = "RAW"
    ) -> None:
        self.rows.append([str(v) for v in values])

    def insert_row(
        self, values: list[str], index: int = 1, value_input_option: str = "RAW"
    ) -> None:
        self.rows.insert(max(0, index - 1), [str(v) for v in values])

    def delete_rows(self, start_index: int) -> None:
        self.rows.pop(start_index - 1)


class TestExpenseAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.tmp_dir.name) / "gastos_test.csv"
        self.repo = ExpenseRepository(self.csv_path)
        self.tools = build_tool_registry(self.repo)
        self.agent = ExpenseAgent(
            llm=RuleBasedMockLLM(), tools=self.tools, verbose=False
        )

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_register_and_summarize_expenses(self) -> None:
        r1 = self.agent.handle_message("gaste 30 soles en almuerzo")
        self.assertIn("S/ 30.00", r1)
        self.assertIn("Alimentación", r1)

        r2 = self.agent.handle_message("pague 12.50 soles de taxi")
        self.assertIn("Transporte", r2)

        resumen = self.agent.handle_message("cuanto llevo gastado?")
        self.assertIn("2 gasto(s)", resumen)
        self.assertIn("S/ 42.50", resumen)

    def test_list_and_delete_last_expense(self) -> None:
        self.agent.handle_message("gaste 20 soles en cafe")
        self.agent.handle_message("gaste 50 soles en libro")

        listed = self.agent.handle_message("muestra mis ultimos gastos")
        self.assertIn("#1", listed)
        self.assertIn("#2", listed)

        deleted = self.agent.handle_message("borra el ultimo")
        self.assertIn("#2", deleted)
        self.assertEqual(len(self.repo.read_all()), 1)

    def test_invalid_or_unknown_message_returns_help(self) -> None:
        reply = self.agent.handle_message("hola que tal")
        self.assertIn("No entendí", reply)


class TestGoogleSheetsRepository(unittest.TestCase):
    def test_initializes_headers_and_runs_agent_flow(self) -> None:
        ws = _FakeWorksheet()
        repo = GoogleSheetsRepository(worksheet=ws)
        self.assertEqual(ws.rows[0], CSV_HEADERS)

        agent = ExpenseAgent(
            llm=RuleBasedMockLLM(),
            tools=build_tool_registry(repo),
            verbose=False,
        )

        r1 = agent.handle_message("gaste 25 soles en almuerzo")
        self.assertIn("S/ 25.00", r1)
        self.assertEqual(len(ws.rows), 2)

        r2 = agent.handle_message("pague 10 dolares de netflix")
        self.assertIn("$ 10.00", r2)
        self.assertIn("Ocio", r2)

        summary = agent.handle_message("cuanto llevo gastado?")
        self.assertIn("2 gasto(s)", summary)
        self.assertIn("S/ 25.00", summary)
        self.assertIn("$ 10.00", summary)

        deleted = agent.handle_message("borra el ultimo gasto")
        self.assertIn("#2", deleted)
        self.assertEqual(len(repo.read_all()), 1)

    def test_delete_last_on_empty_sheet_returns_none(self) -> None:
        ws = _FakeWorksheet([CSV_HEADERS])
        repo = GoogleSheetsRepository(worksheet=ws)
        self.assertIsNone(repo.delete_last())

    def test_sheets_cache_eliminates_redundant_reads(self) -> None:
        class _CountingWorksheet(_FakeWorksheet):
            def __init__(self) -> None:
                super().__init__([CSV_HEADERS])
                self.read_calls = 0

            def get_all_values(self) -> list[list[str]]:
                self.read_calls += 1
                return super().get_all_values()

        ws = _CountingWorksheet()
        repo = GoogleSheetsRepository(worksheet=ws, cache_ttl_seconds=60.0)
        reads_after_init = ws.read_calls  # 1 en _ensure_headers

        repo.add_expense(monto=25, descripcion="Almuerzo", categoria="Alimentación")
        repo.summarize(cuenta="personal")
        repo.query_expenses(cuenta="personal")
        repo.add_expense(monto=40, descripcion="Hostal", categoria="Alojamiento")
        repo.summarize(cuenta="personal")

        # Solo 1 lectura inicial para poblar caché; las escrituras y consultas posteriores no releen.
        self.assertEqual(ws.read_calls, reads_after_init + 1)
        self.assertEqual(len(repo.read_all()), 2)


class _FakeHttpResponse:
    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        return self._payload


class TestGeminiAndServer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.csv_path = Path(self.tmp_dir.name) / "gastos_srv.csv"
        self.agenda_path = Path(self.tmp_dir.name) / "agenda_srv.csv"
        self.repo = ExpenseRepository(self.csv_path)
        self.cal_repo = LocalCalendarRepository(self.agenda_path)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_gemini_client_executes_tool_call_and_final_answer(self) -> None:
        calls: list[dict] = []

        def fake_post(url, headers=None, json=None, timeout=None):
            calls.append(json)
            if len(calls) == 1:
                return _FakeHttpResponse(
                    {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {
                                            "functionCall": {
                                                "name": "registrar_gasto",
                                                "args": {
                                                    "monto": 18,
                                                    "descripcion": "Café con leche",
                                                    "categoria": "Alimentación",
                                                    "moneda": "PEN",
                                                },
                                            }
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                )
            return _FakeHttpResponse(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": "Listo, anoté S/ 18.00 en Café con leche."}]
                            }
                        }
                    ]
                }
            )

        llm = GeminiLLMClient(api_key="test-key", http_post=fake_post)
        agent = ExpenseAgent(
            llm=llm, tools=build_tool_registry(self.repo), verbose=False
        )
        reply = agent.handle_message("me tomé un café de 18 soles")
        self.assertIn("18.00", reply)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(self.repo.read_all()), 1)

    def test_gemini_503_retries_fallback_model_and_local_safety_net(self) -> None:
        urls_called: list[str] = []

        def flaky_post(url, headers=None, json=None, timeout=None):
            urls_called.append(url)
            # Intento 1 falla con 503; reintento 2 responde tool_call con thoughtSignature
            if len(urls_called) == 1:
                return _FakeHttpResponse({"error": "overloaded"}, status_code=503)
            if len(urls_called) == 2:
                return _FakeHttpResponse(
                    {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {
                                            "functionCall": {
                                                "name": "registrar_gasto",
                                                "args": {
                                                    "monto": 15.9,
                                                    "descripcion": "Pollo",
                                                    "categoria": "Alimentación",
                                                    "moneda": "PEN",
                                                },
                                            },
                                            "thoughtSignature": "sig_abc",
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                )
            # Paso 2: todos los intentos (incluyendo modelo fallback) devuelven 503 -> activa red local
            return _FakeHttpResponse({"error": "still overloaded"}, status_code=503)

        llm = GeminiLLMClient(
            api_key="test-key",
            http_post=flaky_post,
            retry_delay_seconds=0.0,
        )
        agent = ExpenseAgent(
            llm=llm, tools=build_tool_registry(self.repo), verbose=False
        )
        reply = agent.handle_message("ayer compré pollo de 15.90")
        self.assertIn("S/ 15.90", reply)
        self.assertIn("Pollo", reply)
        self.assertEqual(len(self.repo.read_all()), 1)
        # Verificó que en el paso 2 también probó el modelo de respaldo gemini-flash-lite-latest
        self.assertTrue(any("gemini-flash-lite-latest" in u for u in urls_called))

    def test_fastapi_chat_pin_and_telegram_whitelist(self) -> None:
        sent_tg: list[dict] = []

        def fake_tg_post(url, json=None, timeout=None):
            sent_tg.append({"url": url, "json": json})
            return _FakeHttpResponse({"ok": True})

        app = create_app(
            repo=self.repo,
            calendar_repo=self.cal_repo,
            llm=RuleBasedMockLLM(),
            access_token="mi-pin-123",
            telegram_bot_token="tg-token",
            telegram_allowed_user_ids={999},
            telegram_webhook_secret="tg-secret",
            telegram_post=fake_tg_post,
        )
        routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}

        with self.assertRaises(HTTPException) as ctx:
            routes["/api/chat"](ChatRequest(message="gaste 10 soles en pan"), x_access_token="mal")
        self.assertEqual(ctx.exception.status_code, 401)

        res = routes["/api/chat"](
            ChatRequest(message="gaste 10 soles en pan"),
            x_access_token="mi-pin-123",
        )
        self.assertIn("S/ 10.00", res["reply"])
        self.assertEqual(res["summary"]["cantidad"], 1)

        ignored = routes["/webhook/telegram"](
            {"message": {"text": "gaste 5 soles en agua", "chat": {"id": 1}, "from": {"id": 111}}},
            x_telegram_bot_api_secret_token="tg-secret",
        )
        self.assertEqual(ignored["ignored"], "unauthorized_user")
        self.assertEqual(len(sent_tg), 0)

        allowed = routes["/webhook/telegram"](
            {"message": {"text": "gaste 15 soles en taxi", "chat": {"id": 1}, "from": {"id": 999}}},
            x_telegram_bot_api_secret_token="tg-secret",
        )
        self.assertTrue(allowed["ok"])
        self.assertEqual(len(sent_tg), 1)
        self.assertIn("Transporte", sent_tg[0]["json"]["text"])

    def test_budget_tracking_and_calendar_exam_flow(self) -> None:
        tools = build_tool_registry(self.repo, calendar_repo=self.cal_repo)
        agent = ExpenseAgent(llm=RuleBasedMockLLM(), tools=tools, verbose=False)

        b_reply = agent.handle_message("mi presupuesto es 500 soles")
        self.assertIn("S/ 500.00", b_reply)
        self.assertIn("Te quedan S/ 500.00", b_reply)

        e_reply = agent.handle_message("gaste 120 soles en supermercado")
        self.assertIn("Te quedan S/ 380.00", e_reply)
        self.assertIn("24.0%", e_reply)

        rem_reply = agent.handle_message("cuanto me queda?")
        self.assertIn("S/ 380.00", rem_reply)

        cal_reply = agent.handle_message("agenda examen de Calculo mañana a las 10:30")
        self.assertIn("Examen", cal_reply)
        self.assertIn("10:30", cal_reply)

        salida_reply = agent.handle_message("salida con silvia el 29 de diciembre de 4pm a 10pm")
        self.assertIn("2026-12-29", salida_reply)
        self.assertIn("16:00", salida_reply)
        self.assertEqual(len(self.repo.read_all()), 1)

        agenda_reply = agent.handle_message("que tengo en mi agenda?")
        self.assertIn("Calculo", agenda_reply)
        self.assertIn("Salida con silvia", agenda_reply)

        agent.handle_message("borra el evento")
        del_reply = agent.handle_message("borra el examen")
        self.assertIn("eliminé de tu agenda", del_reply)
        self.assertEqual(len(self.cal_repo.read_all()), 0)

    def test_personal_rules_hostal_past_expense_future_plan_and_clarification(self) -> None:
        tools = build_tool_registry(self.repo, calendar_repo=self.cal_repo)
        agent = ExpenseAgent(llm=RuleBasedMockLLM(), tools=tools, verbose=False)

        # 1) "40 soles h" -> Hostal, categoría Alojamiento, fecha hoy
        r_h = agent.handle_message("40 soles h")
        self.assertIn("S/ 40.00", r_h)
        self.assertIn("Hostal", r_h)
        self.assertIn("Alojamiento", r_h)

        # 2) "ayer gaste en 40 h" -> Hostal, fecha ayer
        r_ayer = agent.handle_message("ayer gaste en 40 h")
        self.assertIn("S/ 40.00", r_ayer)
        self.assertIn("Hostal", r_ayer)

        # 3) "el 28 gaste en 40 h" -> monto 40 (NO 28), fecha día 28 pasada
        r_28 = agent.handle_message("el 28 gaste en 40 h")
        self.assertIn("S/ 40.00", r_28)
        self.assertIn("Hostal", r_28)
        self.assertIn("-28]", r_28)

        # 4) Plan con mes + rango "30 de julio de 4 a 7pm" -> fecha futura, 16:00, 180 min
        r_plan = agent.handle_message("30 de julio de 4 a 7pm salida con silvia")
        self.assertIn("-07-30", r_plan)
        self.assertIn("16:00", r_plan)
        ev = self.cal_repo.read_all()[-1]
        self.assertEqual(ev["duracion_minutos"], "180")
        self.assertGreaterEqual(ev["fecha"], "2026-12-20")

        # 5) Mensaje ambiguo -> pregunta antes de guardar, luego ejecuta según respuesta
        q_reply = agent.handle_message("40 h")
        self.assertIn("¿Lo anoto como **gasto** o como **plan en tu calendario**?", q_reply)
        count_before = len(self.repo.read_all())
        confirm_reply = agent.handle_message("gasto")
        self.assertIn("S/ 40.00", confirm_reply)
        self.assertIn("Hostal", confirm_reply)
        self.assertEqual(len(self.repo.read_all()), count_before + 1)

    def test_google_calendar_repository_with_fake_session(self) -> None:
        class _FakeCalSession:
            def __init__(self) -> None:
                self.items: dict[str, dict] = {}

            def post(self, url, json=None, timeout=None):
                item = {
                    "id": "evt_1",
                    "summary": json["summary"],
                    "description": json.get("description", ""),
                    "start": json["start"],
                    "end": json["end"],
                }
                self.items["evt_1"] = item
                return _FakeHttpResponse(item)

            def get(self, url, params=None, timeout=None):
                if url.endswith("/evt_1"):
                    return _FakeHttpResponse(self.items["evt_1"])
                return _FakeHttpResponse({"items": list(self.items.values())})

            def delete(self, url, timeout=None):
                self.items.pop("evt_1", None)
                return _FakeHttpResponse({})

        gcal = GoogleCalendarRepository(
            calendar_id="user@gmail.com", session=_FakeCalSession()
        )
        created = gcal.add_event(
            titulo="Examen de Física",
            fecha="2026-12-25",
            hora="09:00",
            categoria="Examen",
        )
        self.assertEqual(created["id"], "evt_1")
        self.assertEqual(created["hora"], "09:00")
        self.assertEqual(len(gcal.list_events(fecha_desde="2026-12-20")), 1)
        removed = gcal.delete_event()
        self.assertIsNotNone(removed)
        self.assertEqual(len(gcal.list_events(fecha_desde="2026-12-20")), 0)

    def test_multi_account_partner_pin_incomes_and_insights(self) -> None:
        app = create_app(
            repo=self.repo,
            calendar_repo=self.cal_repo,
            llm=RuleBasedMockLLM(),
            access_token="owner-secret",
            partner_access_token="partner-secret",
        )
        routes = {r.path: r.endpoint for r in app.routes if hasattr(r, "endpoint")}

        # Owner ve ambas cuentas y calendario
        me_owner = routes["/api/auth/me"](x_access_token="owner-secret")
        self.assertEqual(me_owner["role"], "owner")
        self.assertEqual(me_owner["allowed_accounts"], ["personal", "pareja"])
        self.assertTrue(me_owner["calendar_enabled"])

        # Partner solo ve pareja y sin calendario
        me_partner = routes["/api/auth/me"](x_access_token="partner-secret")
        self.assertEqual(me_partner["role"], "partner")
        self.assertEqual(me_partner["allowed_accounts"], ["pareja"])
        self.assertFalse(me_partner["calendar_enabled"])

        # Partner bloqueado de personal y de calendario (403)
        with self.assertRaises(HTTPException) as ctx_pers:
            routes["/api/summary"](categoria=None, cuenta="personal", mes=None, x_access_token="partner-secret")
        self.assertEqual(ctx_pers.exception.status_code, 403)

        with self.assertRaises(HTTPException) as ctx_cal:
            routes["/api/agenda"](fecha_desde=None, limite=10, x_access_token="partner-secret")
        self.assertEqual(ctx_cal.exception.status_code, 403)

        # Partner escribe "40 h" y suma ingreso 300 en Cuenta de Pareja
        routes["/api/records"](
            RecordCreateRequest(
                monto=300,
                descripcion="Aporte conjunto",
                tipo="ingreso",
                cuenta="pareja",
                fecha="2026-12-02",
            ),
            x_access_token="partner-secret",
        )
        chat_res = routes["/api/chat"](
            ChatRequest(message="40 h", cuenta="pareja"),
            x_access_token="partner-secret",
        )
        self.assertEqual(chat_res["cuenta"], "pareja")
        self.assertIn("Hostal", chat_res["reply"])
        self.assertEqual(chat_res["summary"]["estado_presupuesto"]["restante"], 260.0)

        # Personal sigue completamente separado (0 gastos)
        personal_sum = routes["/api/summary"](
            categoria=None, cuenta="personal", mes="2026-12", x_access_token="owner-secret"
        )
        self.assertEqual(personal_sum["cantidad"], 0)

        # Insights por mes y semanas para Pareja
        ins = routes["/api/insights"](
            cuenta="pareja", mes="2026-12", x_access_token="partner-secret"
        )
        self.assertEqual(ins["gastado"], 40.0)
        self.assertEqual(ins["ingresos"], 300.0)
        self.assertEqual(len(ins["semanas"]), 4)
        self.assertEqual(ins["categorias"][0]["categoria"], "Alojamiento")
        self.assertEqual(ins["categorias"][0]["porcentaje"], 100.0)

    def test_security_fail_closed_rate_limits_cookies_csrf_and_scopes(self) -> None:
        # 1) Fail-closed si no hay APP_ACCESS_TOKEN configurado (503, nunca 'owner')
        app_no_pin = create_app(
            repo=self.repo,
            calendar_repo=self.cal_repo,
            llm=RuleBasedMockLLM(),
            access_token="",
            partner_access_token="",
        )
        r_no_pin = {r.path: r.endpoint for r in app_no_pin.routes if hasattr(r, "endpoint")}
        with self.assertRaises(HTTPException) as ctx_503:
            r_no_pin["/api/auth/me"](request=None, x_access_token=None)
        self.assertEqual(ctx_503.exception.status_code, 503)

        # 2) Rechaza PINs duplicados entre dueño y colaborador
        with self.assertRaises(ValueError):
            create_app(
                repo=self.repo,
                calendar_repo=self.cal_repo,
                llm=RuleBasedMockLLM(),
                access_token="same-pin",
                partner_access_token="same-pin",
            )

        # 3) Webhook de Telegram cerrado por defecto si falta secreto o lista blanca
        app_sec = create_app(
            repo=self.repo,
            calendar_repo=self.cal_repo,
            llm=RuleBasedMockLLM(),
            access_token="owner-strong-pin",
            partner_access_token="partner-strong-pin",
            telegram_bot_token="tg-only-token",
            telegram_webhook_secret="",
            telegram_allowed_user_ids=set(),
            chat_rate_limit_per_min=2,
        )
        routes = {r.path: r.endpoint for r in app_sec.routes if hasattr(r, "endpoint")}
        with self.assertRaises(HTTPException) as ctx_tg:
            routes["/webhook/telegram"](
                {"message": {"text": "hola", "chat": {"id": 1}, "from": {"id": 1}}},
                x_telegram_bot_api_secret_token=None,
            )
        self.assertEqual(ctx_tg.exception.status_code, 503)

        # 4) Login emite cookie HttpOnly firmada y valida CSRF en mutaciones
        resp = Response()
        login_out = routes["/api/auth/login"](
            LoginRequest(pin="owner-strong-pin"), response=resp, request=None
        )
        self.assertEqual(login_out["role"], "owner")
        set_cookie_hdr = resp.headers.get("set-cookie", "")
        self.assertIn(f"{SESSION_COOKIE_NAME}=", set_cookie_hdr)
        self.assertIn("HttpOnly", set_cookie_hdr)
        cookie_val = set_cookie_hdr.split(f"{SESSION_COOKIE_NAME}=", 1)[1].split(";", 1)[0]

        class _FakeReq:
            def __init__(self, cookies: dict, headers: dict) -> None:
                self.cookies = cookies
                self.headers = headers
                self.client = None

        # Sin X-Requested-With -> CSRF bloqueado (403)
        with self.assertRaises(HTTPException) as ctx_csrf:
            routes["/api/chat"](
                ChatRequest(message="hola", cuenta="personal"),
                request=_FakeReq({SESSION_COOKIE_NAME: cookie_val}, {}),
                x_access_token=None,
                x_requested_with=None,
            )
        self.assertEqual(ctx_csrf.exception.status_code, 403)

        # Con X-Requested-With: fetch -> permitido y sujeto a rate limit (2/min)
        req_ok = _FakeReq({SESSION_COOKIE_NAME: cookie_val}, {"x-requested-with": "fetch"})
        routes["/api/chat"](
            ChatRequest(message="hola", cuenta="personal"),
            request=req_ok,
            x_access_token=None,
            x_requested_with="fetch",
        )
        routes["/api/chat"](
            ChatRequest(message="hola", cuenta="personal"),
            request=req_ok,
            x_access_token=None,
            x_requested_with="fetch",
        )
        with self.assertRaises(HTTPException) as ctx_rl:
            routes["/api/chat"](
                ChatRequest(message="hola", cuenta="personal"),
                request=req_ok,
                x_access_token=None,
                x_requested_with="fetch",
            )
        self.assertEqual(ctx_rl.exception.status_code, 429)

        # 5) Fuerza bruta en login -> bloqueado con 429 tras 8 intentos fallidos
        for _ in range(8):
            with self.assertRaises(HTTPException) as ctx_401:
                routes["/api/auth/login"](
                    LoginRequest(pin="wrong-pin"), response=Response(), request=None
                )
            self.assertEqual(ctx_401.exception.status_code, 401)
        with self.assertRaises(HTTPException) as ctx_bf:
            routes["/api/auth/login"](
                LoginRequest(pin="owner-strong-pin"), response=Response(), request=None
            )
        self.assertEqual(ctx_bf.exception.status_code, 429)

        # 6) Tope diario de cuota Gemini
        tracker = DailyQuotaTracker(max_calls_per_day=2)
        self.assertEqual(tracker.consume(), 1)
        self.assertEqual(tracker.consume(), 2)
        with self.assertRaises(DailyQuotaExceededError):
            tracker.consume()

        # 7) Principio de mínimo privilegio en scopes de Google
        self.assertEqual(
            GoogleSheetsRepository(sheet_id="dummy_id")._active_scopes(),
            SHEETS_ONLY_SCOPES,
        )
        self.assertEqual(
            CALENDAR_SCOPES, ("https://www.googleapis.com/auth/calendar.events",)
        )


if __name__ == "__main__":
    unittest.main()
