"""Repositorio de movimientos financieros respaldado por Google Sheets.

Soporta múltiples cuentas (``personal`` y ``pareja``), gastos e ingresos,
presupuestos independientes por cuenta y migración automática de cabeceras
desde el formato original de 6 columnas al nuevo de 8 columnas.
"""

from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path
import time
from typing import Any

from tools import (
    CSV_HEADERS,
    build_expense_row,
    filter_expenses,
    normalize_account,
    normalize_row,
    summarize_expenses,
)

DEFAULT_CREDENTIALS_PATH = Path(__file__).resolve().parent / "credentials.json"
SHEETS_ONLY_SCOPES = ("https://www.googleapis.com/auth/spreadsheets",)
SHEETS_BY_NAME_SCOPES = (
    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive.readonly",
)
BUDGET_HEADERS = ["cuenta", "monto", "moneda", "actualizado"]


def _load_gspread() -> tuple[Any, Any]:
    """Importa gspread y Credentials de forma perezosa para no romper el modo local."""
    try:
        import gspread
        from google.oauth2.service_account import Credentials
    except ImportError as exc:
        raise RuntimeError(
            "Para usar Google Sheets instala las dependencias: pip install -r requirements.txt"
        ) from exc
    return gspread, Credentials


class GoogleSheetsRepository:
    """Repositorio que persiste gastos, ingresos y presupuestos en Google Sheets."""

    def __init__(
        self,
        worksheet: Any | None = None,
        sheet_id: str | None = None,
        sheet_name: str | None = None,
        worksheet_name: str | None = None,
        credentials_file: str | Path | None = None,
        credentials_json: str | None = None,
        cache_ttl_seconds: float = 60.0,
    ) -> None:
        self._worksheet = worksheet
        self._spreadsheet: Any | None = None
        self._budget_ws: Any | None = None
        self._memory_budgets: dict[str, dict[str, Any]] = {}
        self._rows_cache: list[dict[str, str]] | None = None
        self._rows_cache_ts: float = 0.0
        self._budgets_loaded: bool = False
        self._budgets_cache_ts: float = 0.0
        self.cache_ttl_seconds = max(0.0, float(cache_ttl_seconds))
        self.sheet_id = sheet_id or os.getenv("GOOGLE_SHEET_ID")
        self.sheet_name = sheet_name or os.getenv("GOOGLE_SHEET_NAME")
        self.worksheet_name = worksheet_name or os.getenv("GOOGLE_WORKSHEET_NAME")
        self.credentials_file = credentials_file
        self.credentials_json = credentials_json or os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON")
        if self._worksheet is not None:
            self._ensure_headers()

    def _is_rows_cache_fresh(self) -> bool:
        return (
            self._rows_cache is not None
            and self.cache_ttl_seconds > 0
            and (time.monotonic() - self._rows_cache_ts) < self.cache_ttl_seconds
        )

    def _is_budgets_cache_fresh(self) -> bool:
        return (
            self._budgets_loaded
            and self.cache_ttl_seconds > 0
            and (time.monotonic() - self._budgets_cache_ts) < self.cache_ttl_seconds
        )

    def invalidate_cache(self) -> None:
        self._rows_cache = None
        self._rows_cache_ts = 0.0
        self._budgets_loaded = False
        self._budgets_cache_ts = 0.0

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

    def _active_scopes(self) -> tuple[str, ...]:
        """Principio de mínimo privilegio: solo spreadsheets cuando se abre por ID."""
        if self.sheet_id:
            return SHEETS_ONLY_SCOPES
        return SHEETS_BY_NAME_SCOPES

    def _build_credentials(self, credentials_cls: Any) -> Any:
        scopes = self._active_scopes()
        if self.credentials_json:
            info = json.loads(self.credentials_json)
            return credentials_cls.from_service_account_info(info, scopes=scopes)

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
        return credentials_cls.from_service_account_file(str(path), scopes=scopes)

    def _ensure_headers(self) -> None:
        ws = self._worksheet
        values = ws.get_all_values()
        if not values or not any(str(c).strip() for c in values[0]):
            if values:
                ws.delete_rows(1)
            ws.insert_row(CSV_HEADERS, index=1, value_input_option="RAW")
            return

        first_row = [str(c).strip().lower() for c in values[0]]
        # Migración automática si la hoja tiene el esquema antiguo de 6 columnas (id..moneda)
        legacy_headers = CSV_HEADERS[:6]
        if first_row[: len(legacy_headers)] == legacy_headers:
            if first_row[: len(CSV_HEADERS)] != CSV_HEADERS:
                if hasattr(ws, "update"):
                    ws.update("A1:H1", [CSV_HEADERS], value_input_option="RAW")
                else:
                    ws.delete_rows(1)
                    ws.insert_row(CSV_HEADERS, index=1, value_input_option="RAW")
            return

        if first_row[: len(CSV_HEADERS)] != CSV_HEADERS:
            ws.insert_row(CSV_HEADERS, index=1, value_input_option="RAW")

    def _row_to_dict(self, headers: list[str], values: list[str]) -> dict[str, str]:
        padded = list(values) + [""] * max(0, len(headers) - len(values))
        raw = {h: str(padded[i]).strip() for i, h in enumerate(headers)}
        return normalize_row(raw)

    def read_all(self, force_refresh: bool = False) -> list[dict[str, str]]:
        """Lee todos los movimientos almacenados en Google Sheets (con caché TTL)."""
        if not force_refresh and self._is_rows_cache_fresh():
            return [dict(r) for r in self._rows_cache or []]

        ws = self._get_worksheet()
        all_rows = ws.get_all_values()
        if len(all_rows) <= 1:
            items: list[dict[str, str]] = []
        else:
            headers = [h.strip().lower() for h in all_rows[0]] or CSV_HEADERS
            items = []
            for raw_row in all_rows[1:]:
                if not any(str(cell).strip() for cell in raw_row):
                    continue
                items.append(self._row_to_dict(headers, raw_row))

        self._rows_cache = [dict(r) for r in items]
        self._rows_cache_ts = time.monotonic()
        return items

    def add_expense(
        self,
        monto: float,
        descripcion: str,
        categoria: str = "Otros",
        moneda: str = "PEN",
        fecha: str | None = None,
        tipo: str = "gasto",
        cuenta: str = "personal",
    ) -> dict[str, Any]:
        """Registra un nuevo gasto o ingreso al final de la hoja y actualiza caché."""
        ws = self._get_worksheet()
        rows = self.read_all()
        expense = build_expense_row(
            rows=rows,
            monto=monto,
            descripcion=descripcion,
            categoria=categoria,
            moneda=moneda,
            fecha=fecha,
            tipo=tipo,
            cuenta=cuenta,
        )
        ordered_values = [expense[h] for h in CSV_HEADERS]
        ws.append_row(ordered_values, value_input_option="USER_ENTERED")
        if self._rows_cache is None:
            self._rows_cache = [dict(r) for r in rows]
        self._rows_cache.append(dict(expense))
        self._rows_cache_ts = time.monotonic()
        return expense

    def query_expenses(
        self,
        categoria: str | None = None,
        fecha_desde: str | None = None,
        limite: int = 10,
        cuenta: str | None = None,
        tipo: str | None = "gasto",
        mes: str | None = None,
    ) -> list[dict[str, str]]:
        """Filtra movimientos por cuenta, tipo, mes, categoría o fecha mínima."""
        return filter_expenses(
            self.read_all(),
            categoria=categoria,
            fecha_desde=fecha_desde,
            limite=limite,
            cuenta=cuenta,
            tipo=tipo,
            mes=mes,
        )

    def summarize(
        self,
        categoria: str | None = None,
        cuenta: str | None = None,
        mes: str | None = None,
    ) -> dict[str, Any]:
        """Calcula totales por moneda, categoría y estado del presupuesto."""
        acc = normalize_account(cuenta) if cuenta else "personal"
        return summarize_expenses(
            self.read_all(),
            categoria=categoria,
            budget=self.get_budget(cuenta=acc),
            cuenta=cuenta,
            mes=mes,
        )

    def _get_or_create_budget_ws(self) -> Any | None:
        if self._budget_ws is not None:
            return self._budget_ws
        if self._spreadsheet is None and self._worksheet is None:
            self._get_worksheet()
        if self._spreadsheet is None:
            return None
        try:
            bws = self._spreadsheet.worksheet("Presupuesto")
        except Exception:
            bws = self._spreadsheet.add_worksheet(title="Presupuesto", rows=10, cols=4)
            bws.append_row(BUDGET_HEADERS, value_input_option="RAW")
            self._budget_ws = bws
            return bws

        rows = bws.get_all_values()
        if not rows:
            bws.append_row(BUDGET_HEADERS, value_input_option="RAW")
        elif [c.strip().lower() for c in rows[0][:3]] == ["monto", "moneda", "actualizado"]:
            migrated = [BUDGET_HEADERS]
            for r in rows[1:]:
                if any(str(c).strip() for c in r):
                    migrated.append(["personal", *(r + ["", "", ""])[:3]])
            bws.clear()
            for r in migrated:
                bws.append_row(r, value_input_option="RAW")
        self._budget_ws = bws
        return bws

    def set_budget(
        self, monto: float, moneda: str = "PEN", cuenta: str = "personal"
    ) -> dict[str, Any]:
        if float(monto) <= 0:
            raise ValueError("El presupuesto debe ser mayor que cero.")
        acc = normalize_account(cuenta)
        data = {
            "cuenta": acc,
            "monto": round(float(monto), 2),
            "moneda": moneda.upper().strip() or "PEN",
            "actualizado": date.today().isoformat(),
        }
        bws = self._get_or_create_budget_ws()
        if bws is None:
            self._memory_budgets[acc] = data
            self._budgets_loaded = True
            self._budgets_cache_ts = time.monotonic()
            return data

        rows = bws.get_all_values()
        for idx in range(len(rows), 1, -1):
            r = rows[idx - 1]
            if r and normalize_account(str(r[0])) == acc:
                bws.delete_rows(idx)

        values = [acc, f"{data['monto']:.2f}", data["moneda"], data["actualizado"]]
        bws.append_row(values, value_input_option="USER_ENTERED")
        self._memory_budgets[acc] = data
        self._budgets_loaded = True
        self._budgets_cache_ts = time.monotonic()
        return data

    def get_budget(self, cuenta: str = "personal") -> dict[str, Any] | None:
        acc = normalize_account(cuenta)
        if self._is_budgets_cache_fresh():
            cached = self._memory_budgets.get(acc)
            return dict(cached) if cached else None

        bws = self._get_or_create_budget_ws()
        if bws is None:
            cached = self._memory_budgets.get(acc)
            return dict(cached) if cached else None

        rows = bws.get_all_values()
        parsed_map: dict[str, dict[str, Any]] = {}
        for raw in rows[1:]:
            if not any(str(c).strip() for c in raw):
                continue
            if len(raw) >= 2 and str(raw[0]).strip().lower() in ("personal", "pareja"):
                row_acc = normalize_account(str(raw[0]))
                amt_raw = raw[1]
                cur_raw = raw[2] if len(raw) > 2 else "PEN"
                upd_raw = raw[3] if len(raw) > 3 else ""
            else:
                row_acc = "personal"
                amt_raw = raw[0]
                cur_raw = raw[1] if len(raw) > 1 else "PEN"
                upd_raw = raw[2] if len(raw) > 2 else ""

            try:
                amount = float(str(amt_raw).replace(",", "."))
                if amount > 0:
                    parsed_map[row_acc] = {
                        "cuenta": row_acc,
                        "monto": round(amount, 2),
                        "moneda": str(cur_raw).strip().upper() or "PEN",
                        "actualizado": str(upd_raw).strip(),
                    }
            except ValueError:
                continue

        self._memory_budgets = parsed_map
        self._budgets_loaded = True
        self._budgets_cache_ts = time.monotonic()
        found = parsed_map.get(acc)
        return dict(found) if found else None

    def delete_last(self, cuenta: str | None = None) -> dict[str, str] | None:
        """Elimina y devuelve el último movimiento (opcionalmente filtrado por cuenta)."""
        ws = self._get_worksheet()
        all_rows = ws.get_all_values()
        if len(all_rows) <= 1:
            self._rows_cache = []
            self._rows_cache_ts = time.monotonic()
            return None

        headers = [h.strip().lower() for h in all_rows[0]] or CSV_HEADERS
        target_acc = normalize_account(cuenta) if cuenta else None
        for row_idx in range(len(all_rows), 1, -1):
            raw_row = all_rows[row_idx - 1]
            if not any(str(cell).strip() for cell in raw_row):
                continue
            parsed = self._row_to_dict(headers, raw_row)
            if target_acc is None or parsed["cuenta"] == target_acc:
                ws.delete_rows(row_idx)
                self._rows_cache = None
                return parsed
        return None

    def delete_by_id(
        self, record_id: str, cuenta: str | None = None
    ) -> dict[str, str] | None:
        """Elimina un movimiento específico por ID (respetando la cuenta)."""
        ws = self._get_worksheet()
        all_rows = ws.get_all_values()
        if len(all_rows) <= 1:
            return None

        headers = [h.strip().lower() for h in all_rows[0]] or CSV_HEADERS
        target_id = str(record_id).strip()
        target_acc = normalize_account(cuenta) if cuenta else None
        for row_idx in range(len(all_rows), 1, -1):
            raw_row = all_rows[row_idx - 1]
            if not any(str(cell).strip() for cell in raw_row):
                continue
            parsed = self._row_to_dict(headers, raw_row)
            if parsed["id"] == target_id and (
                target_acc is None or parsed["cuenta"] == target_acc
            ):
                ws.delete_rows(row_idx)
                self._rows_cache = None
                return parsed
        return None
