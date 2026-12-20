"""Repositorio de gastos respaldado por Google Sheets (Fase 2).

Implementa los mismos métodos que ``ExpenseRepository`` para poder
intercambiar el almacenamiento CSV local por una hoja real en Google Drive
sin modificar ``agent.py`` ni ``llm_mock.py``.
"""

from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path
from typing import Any

from tools import (
    CSV_HEADERS,
    build_expense_row,
    filter_expenses,
    summarize_expenses,
)

DEFAULT_CREDENTIALS_PATH = Path(__file__).resolve().parent / "credentials.json"
SCOPES = (
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive",
)


def _load_gspread() -> tuple[Any, Any]:
    """Importa gspread y Credentials de forma perezosa para no romper la Fase 1."""
    try:
        import gspread
        from google.oauth2.service_account import Credentials
    except ImportError as exc:
        raise RuntimeError(
            "Para usar Google Sheets instala las dependencias de Fase 2: "
            "pip install -r requirements.txt"
        ) from exc
    return gspread, Credentials


class GoogleSheetsRepository:
    """Repositorio que persiste los gastos en una hoja de Google Sheets."""

    def __init__(
        self,
        worksheet: Any | None = None,
        sheet_id: str | None = None,
        sheet_name: str | None = None,
        worksheet_name: str | None = None,
        credentials_file: str | Path | None = None,
        credentials_json: str | None = None,
    ) -> None:
        self._worksheet = worksheet
        self._spreadsheet: Any | None = None
        self._memory_budget: dict[str, Any] | None = None
        self.sheet_id = sheet_id or os.getenv("GOOGLE_SHEET_ID")
        self.sheet_name = sheet_name or os.getenv("GOOGLE_SHEET_NAME")
        self.worksheet_name = worksheet_name or os.getenv("GOOGLE_WORKSHEET_NAME")
        self.credentials_file = credentials_file
        self.credentials_json = credentials_json or os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON")
        if self._worksheet is not None:
            self._ensure_headers()

    def _get_worksheet(self) -> Any:
        if self._worksheet is not None:
            return self._worksheet

        gspread, Credentials = _load_gspread()
        creds = self._build_credentials(Credentials)
        client = gspread.authorize(creds)

        if self.sheet_id:
            spreadsheet = client.open_by_key(self.sheet_id)
        elif self.sheet_name:
            spreadsheet = client.open(self.sheet_name)
        else:
            raise RuntimeError(
                "Falta configurar GOOGLE_SHEET_ID o GOOGLE_SHEET_NAME en las variables de entorno."
            )

        self._spreadsheet = spreadsheet
        self._worksheet = (
            spreadsheet.worksheet(self.worksheet_name)
            if self.worksheet_name
            else spreadsheet.sheet1
        )
        self._ensure_headers()
        return self._worksheet

    def _build_credentials(self, credentials_cls: Any) -> Any:
        if self.credentials_json:
            info = json.loads(self.credentials_json)
            return credentials_cls.from_service_account_info(info, scopes=SCOPES)

        candidate = (
            self.credentials_file
            or os.getenv("GOOGLE_SERVICE_ACCOUNT_FILE")
            or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        )
        if candidate:
            path = Path(candidate)
        elif DEFAULT_CREDENTIALS_PATH.exists():
            path = DEFAULT_CREDENTIALS_PATH
        else:
            raise RuntimeError(
                "No se encontraron credenciales de Google. Define GOOGLE_SERVICE_ACCOUNT_FILE, "
                "GOOGLE_SERVICE_ACCOUNT_JSON o coloca credentials.json en la carpeta del proyecto."
            )

        if not path.exists():
            raise RuntimeError(f"No existe el archivo de credenciales: {path}")
        return credentials_cls.from_service_account_file(str(path), scopes=SCOPES)

    def _ensure_headers(self) -> None:
        ws = self._worksheet
        values = ws.get_all_values()
        if not values or not any(str(c).strip() for c in values[0]):
            if values:
                ws.delete_rows(1)
            ws.insert_row(CSV_HEADERS, index=1, value_input_option="RAW")
            return

        first_row = [str(c).strip().lower() for c in values[0]]
        if first_row[: len(CSV_HEADERS)] != CSV_HEADERS:
            ws.insert_row(CSV_HEADERS, index=1, value_input_option="RAW")

    def _row_to_dict(self, headers: list[str], values: list[str]) -> dict[str, str]:
        padded = list(values) + [""] * max(0, len(headers) - len(values))
        row = {h: str(padded[i]).strip() for i, h in enumerate(headers)}
        raw_amount = row.get("monto", "0").replace(",", ".")
        try:
            row["monto"] = f"{float(raw_amount):.2f}"
        except ValueError:
            row["monto"] = "0.00"
        return row

    def read_all(self) -> list[dict[str, str]]:
        """Lee todos los gastos almacenados en la hoja de Google Sheets."""
        ws = self._get_worksheet()
        all_rows = ws.get_all_values()
        if len(all_rows) <= 1:
            return []

        headers = [h.strip().lower() for h in all_rows[0]] or CSV_HEADERS
        items: list[dict[str, str]] = []
        for raw_row in all_rows[1:]:
            if not any(str(cell).strip() for cell in raw_row):
                continue
            items.append(self._row_to_dict(headers, raw_row))
        return items

    def add_expense(
        self,
        monto: float,
        descripcion: str,
        categoria: str = "Otros",
        moneda: str = "PEN",
        fecha: str | None = None,
    ) -> dict[str, Any]:
        """Registra un nuevo gasto al final de la hoja y devuelve la fila creada."""
        ws = self._get_worksheet()
        rows = self.read_all()
        expense = build_expense_row(
            rows=rows,
            monto=monto,
            descripcion=descripcion,
            categoria=categoria,
            moneda=moneda,
            fecha=fecha,
        )
        ordered_values = [expense[h] for h in CSV_HEADERS]
        ws.append_row(ordered_values, value_input_option="USER_ENTERED")
        return expense

    def query_expenses(
        self,
        categoria: str | None = None,
        fecha_desde: str | None = None,
        limite: int = 10,
    ) -> list[dict[str, str]]:
        """Filtra gastos por categoría o fecha mínima."""
        return filter_expenses(
            self.read_all(),
            categoria=categoria,
            fecha_desde=fecha_desde,
            limite=limite,
        )

    def summarize(self, categoria: str | None = None) -> dict[str, Any]:
        """Calcula totales por moneda, categoría y estado del presupuesto."""
        return summarize_expenses(
            self.read_all(), categoria=categoria, budget=self.get_budget()
        )

    def _get_or_create_budget_ws(self) -> Any | None:
        if self._spreadsheet is None and self._worksheet is None:
            self._get_worksheet()
        if self._spreadsheet is None:
            return None
        try:
            return self._spreadsheet.worksheet("Presupuesto")
        except Exception:
            ws = self._spreadsheet.add_worksheet(title="Presupuesto", rows=5, cols=3)
            ws.append_row(["monto", "moneda", "actualizado"], value_input_option="RAW")
            return ws

    def set_budget(self, monto: float, moneda: str = "PEN") -> dict[str, Any]:
        if float(monto) <= 0:
            raise ValueError("El presupuesto debe ser mayor que cero.")
        data = {
            "monto": round(float(monto), 2),
            "moneda": moneda.upper().strip() or "PEN",
            "actualizado": date.today().isoformat(),
        }
        bws = self._get_or_create_budget_ws()
        if bws is None:
            self._memory_budget = data
            return data

        rows = bws.get_all_values()
        values = [f"{data['monto']:.2f}", data["moneda"], data["actualizado"]]
        if len(rows) >= 2:
            bws.delete_rows(2)
        bws.append_row(values, value_input_option="USER_ENTERED")
        self._memory_budget = data
        return data

    def get_budget(self) -> dict[str, Any] | None:
        bws = self._get_or_create_budget_ws()
        if bws is None:
            return self._memory_budget
        rows = bws.get_all_values()
        if len(rows) < 2 or not any(str(c).strip() for c in rows[1]):
            return None
        raw = rows[1]
        try:
            amount = float(str(raw[0]).replace(",", "."))
            if amount <= 0:
                return None
            currency = str(raw[1]).strip().upper() if len(raw) > 1 and raw[1] else "PEN"
            updated = str(raw[2]).strip() if len(raw) > 2 else ""
            return {"monto": round(amount, 2), "moneda": currency, "actualizado": updated}
        except ValueError:
            return None

    def delete_last(self) -> dict[str, str] | None:
        """Elimina y devuelve el último gasto registrado en la hoja, o None si está vacía."""
        ws = self._get_worksheet()
        all_rows = ws.get_all_values()
        if len(all_rows) <= 1:
            return None

        headers = [h.strip().lower() for h in all_rows[0]] or CSV_HEADERS
        for row_idx in range(len(all_rows), 1, -1):
            raw_row = all_rows[row_idx - 1]
            if any(str(cell).strip() for cell in raw_row):
                removed = self._row_to_dict(headers, raw_row)
                ws.delete_rows(row_idx)
                return removed
        return None
