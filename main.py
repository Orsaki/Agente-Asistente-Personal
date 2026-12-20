"""Simulador de chat tipo WhatsApp en consola para el agente controlador de gastos."""

from __future__ import annotations

import argparse
import os

from agent import ExpenseAgent
from calendar_tools import (
    DEFAULT_AGENDA_PATH,
    CalendarStorage,
    GoogleCalendarRepository,
    LocalCalendarRepository,
)
from config import load_dotenv
from llm_gemini import GeminiLLMClient
from llm_mock import InteractiveHumanMockLLM, LLMClient, RuleBasedMockLLM
from sheets_repo import GoogleSheetsRepository
from tools import DEFAULT_STORAGE_PATH, ExpenseRepository, ExpenseStorage, build_tool_registry


DEMO_MESSAGES = [
    "mi presupuesto es 500 soles",
    "gaste 30 soles en almuerzo",
    "ayer pague 15.50 soles de taxi",
    "cuanto me queda?",
    "agenda examen de Calculo mañana a las 10:00",
    "que tengo en mi agenda?",
]


def run_demo(agent: ExpenseAgent, storage_label: str) -> None:
    print(f"=== DEMO SIMULADA (almacenamiento: {storage_label}) ===\n")
    for text in DEMO_MESSAGES:
        print(f"Tú (WhatsApp): {text}")
        reply = agent.handle_message(text)
        print(f"Agente: {reply}\n")


def run_chat(agent: ExpenseAgent, storage_label: str) -> None:
    print("=== Simulador: Agente Controlador de Gastos ===")
    print(f"Almacenamiento activo: {storage_label}")
    print("Escribe un mensaje (ej. 'gaste 30 soles en cafe') o 'salir' para terminar.\n")

    while True:
        try:
            text = input("Tú (WhatsApp): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nHasta luego.")
            break

        if not text:
            continue
        if text.lower() in {"salir", "exit", "quit"}:
            print("Chat finalizado.")
            break

        reply = agent.handle_message(text)
        print(f"Agente: {reply}\n")


def build_storage(backend: str) -> tuple[ExpenseStorage, str]:
    if backend == "sheets":
        return GoogleSheetsRepository(), "Google Sheets (Drive)"
    return ExpenseRepository(DEFAULT_STORAGE_PATH), str(DEFAULT_STORAGE_PATH)


def build_calendar(backend: str) -> tuple[CalendarStorage, str]:
    if backend == "gcal":
        return GoogleCalendarRepository(), "Google Calendar"
    return LocalCalendarRepository(DEFAULT_AGENDA_PATH), str(DEFAULT_AGENDA_PATH)


def build_llm(mode: str) -> LLMClient:
    if mode == "interactive":
        return InteractiveHumanMockLLM()
    if mode == "gemini":
        return GeminiLLMClient()
    if mode == "auto" and os.getenv("GEMINI_API_KEY"):
        return GeminiLLMClient()
    return RuleBasedMockLLM()


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Agente controlador de gastos.")
    parser.add_argument(
        "--mode",
        choices=("auto", "mock", "gemini", "interactive"),
        default="auto",
        help="auto = usa Gemini si hay GEMINI_API_KEY, si no mock; interactive = tú decides.",
    )
    parser.add_argument(
        "--storage",
        choices=("csv", "sheets"),
        default=os.getenv("STORAGE_BACKEND", "csv"),
        help="csv = archivo local gastos.csv; sheets = Google Sheets en Drive.",
    )
    parser.add_argument(
        "--calendar",
        choices=("local", "gcal"),
        default=os.getenv("CALENDAR_BACKEND", "local"),
        help="local = archivo agenda.csv; gcal = Google Calendar real.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Ejecuta una conversación de ejemplo automática y sale.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Oculta los pasos internos del agente.",
    )
    args = parser.parse_args()

    repo, storage_label = build_storage(args.storage)
    calendar_repo, cal_label = build_calendar(args.calendar)
    tools = build_tool_registry(repo, calendar_repo=calendar_repo)
    llm = build_llm(args.mode)
    agent = ExpenseAgent(llm=llm, tools=tools, verbose=not args.quiet)

    combined_label = f"Gastos: {storage_label} | Agenda: {cal_label}"
    if args.demo:
        run_demo(agent, combined_label)
    else:
        run_chat(agent, combined_label)


if __name__ == "__main__":
    main()
