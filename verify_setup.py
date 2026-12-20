"""Diagnóstico paso a paso para verificar Google Sheets, Google Calendar y Gemini.

Ejecuta este script después de configurar tu archivo .env y credentials.json
para comprobar que todo está conectado antes de subirlo a la nube.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from calendar_tools import GoogleCalendarRepository
from config import load_dotenv
from sheets_repo import DEFAULT_CREDENTIALS_PATH, GoogleSheetsRepository


def _read_service_account_metadata() -> tuple[str | None, str | None, str | None]:
    """Devuelve (project_id, client_email, error) sin imprimir claves privadas."""
    raw_json = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
    if raw_json:
        try:
            data = json.loads(raw_json)
            return data.get("project_id"), data.get("client_email"), None
        except json.JSONDecodeError as exc:
            return None, None, f"GOOGLE_SERVICE_ACCOUNT_JSON no es JSON válido: {exc}"

    candidate = (
        os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE")
        or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    )
    path = Path(candidate) if candidate else DEFAULT_CREDENTIALS_PATH
    if not path.exists():
        return None, None, f"No se encontró el archivo {path.name} en la carpeta."

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("project_id"), data.get("client_email"), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, None, f"No se pudo leer {path}: {exc}"


def main() -> None:
    load_dotenv()
    print("=== Diagnóstico de Configuración: Mi Asistente Personal ===\n")

    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.exists():
        print("[OK] Archivo .env detectado.")
    else:
        print("[AVISO] Aún no existe .env (puedes copiar .env.example a .env).")

    pin = os.getenv("APP_ACCESS_TOKEN", "").strip()
    if pin and pin != "cambia_esta_clave_secreta":
        print("[OK] APP_ACCESS_TOKEN configurado (PIN privado activo).")
    else:
        print("[PENDIENTE] Define un APP_ACCESS_TOKEN propio en .env antes de subir a la nube.")

    project_id, client_email, cred_err = _read_service_account_metadata()
    if cred_err:
        print(f"[PENDIENTE] Credenciales de Google: {cred_err}")
    else:
        print(f"[OK] Cuenta de servicio detectada (proyecto: {project_id})")
        print(f"     Comparte tu Sheet y tu Calendar con este correo:\n     👉 {client_email}")

    print("\n--- Prueba de Google Sheets ---")
    sheet_id = os.getenv("GOOGLE_SHEET_ID", "").strip()
    if not sheet_id or sheet_id == "tu_sheet_id_aqui":
        print("[PENDIENTE] Configura GOOGLE_SHEET_ID en .env.")
    elif cred_err:
        print("[OMITIDO] Falta credentials.json para probar Google Sheets.")
    else:
        try:
            repo = GoogleSheetsRepository(sheet_id=sheet_id)
            rows = repo.read_all()
            print(f"[OK] Conectado a Google Sheets correctamente ({len(rows)} gasto(s) actuales).")
        except Exception as exc:
            print(f"[ERROR] No se pudo acceder a Google Sheets: {exc}")
            print("        Verifica habilitar Google Sheets API / Drive API y compartir la hoja con el correo de arriba.")

    print("\n--- Prueba de Google Calendar ---")
    cal_id = os.getenv("GOOGLE_CALENDAR_ID", "").strip()
    if not cal_id or cal_id == "tu_correo@gmail.com":
        print("[PENDIENTE] Configura GOOGLE_CALENDAR_ID (tu correo Gmail) en .env.")
    elif cred_err:
        print("[OMITIDO] Falta credentials.json para probar Google Calendar.")
    else:
        try:
            cal = GoogleCalendarRepository(calendar_id=cal_id)
            events = cal.list_events(limite=3)
            print(f"[OK] Conectado a Google Calendar correctamente ({len(events)} próximo(s) evento(s)).")
        except Exception as exc:
            print(f"[ERROR] No se pudo acceder a Google Calendar: {exc}")
            print("        Verifica habilitar Google Calendar API y compartir tu calendario con el correo de arriba.")

    print("\n--- Prueba de Cerebro IA (Gemini) ---")
    if os.getenv("GEMINI_API_KEY", "").strip():
        print("[OK] GEMINI_API_KEY detectada (usará Gemini con Function Calling).")
    else:
        print("[INFO] GEMINI_API_KEY vacía (usará el modo por reglas gratuito local).")


if __name__ == "__main__":
    main()
