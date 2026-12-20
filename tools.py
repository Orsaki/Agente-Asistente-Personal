"""Herramientas locales del agente controlador de gastos.

Guarda los registros en un archivo CSV local con la misma estructura tabular
que luego usará Google Sheets en Google Drive.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Protocol


CSV_HEADERS = ["id", "fecha", "descripcion", "categoria", "monto", "moneda"]

DEFAULT_STORAGE_PATH = Path(__file__).resolve().parent / "gastos.csv"


class ExpenseStorage(Protocol):
    """Contrato común para cualquier repositorio de gastos (CSV, Google Sheets, etc.)."""

    def add_expense(
        self,
        monto: float,
        descripcion: str,
        categoria: str = "Otros",
        moneda: str = "PEN",
        fecha: str | None = None,
    ) -> dict[str, Any]: ...

    def query_expenses(
        self,
        categoria: str | None = None,
        fecha_desde: str | None = None,
        limite: int = 10,
    ) -> list[dict[str, str]]: ...

    def summarize(self, categoria: str | None = None) -> dict[str, Any]: ...

    def delete_last(self) -> dict[str, str] | None: ...

    def set_budget(self, monto: float, moneda: str = "PEN") -> dict[str, Any]: ...

    def get_budget(self) -> dict[str, Any] | None: ...


def build_expense_row(
    rows: list[dict[str, str]],
    monto: float,
    descripcion: str,
    categoria: str = "Otros",
    moneda: str = "PEN",
    fecha: str | None = None,
) -> dict[str, str]:
    """Construye una fila normalizada de gasto y asigna el siguiente ID."""
    if float(monto) <= 0:
        raise ValueError("El monto debe ser mayor que cero.")

    next_id = max((int(r["id"]) for r in rows if str(r.get("id", "")).isdigit()), default=0) + 1
    return {
        "id": str(next_id),
        "fecha": (fecha or "").strip() or date.today().isoformat(),
        "descripcion": descripcion.strip() or "Gasto sin descripción",
        "categoria": categoria.strip() or "Otros",
        "monto": f"{float(monto):.2f}",
        "moneda": moneda.upper().strip() or "PEN",
    }


def filter_expenses(
    rows: list[dict[str, str]],
    categoria: str | None = None,
    fecha_desde: str | None = None,
    limite: int = 10,
) -> list[dict[str, str]]:
    """Filtra filas por categoría o fecha mínima y devuelve los últimos registros."""
    filtered = rows
    if categoria:
        target = categoria.strip().lower()
        filtered = [r for r in filtered if str(r.get("categoria", "")).lower() == target]
    if fecha_desde:
        filtered = [r for r in filtered if str(r.get("fecha", "")) >= fecha_desde]
    return filtered[-max(1, limite) :]


def compute_budget_status(
    rows: list[dict[str, str]],
    budget: dict[str, Any] | None,
    target_month: str | None = None,
) -> dict[str, Any] | None:
    """Calcula cuánto se ha gastado y cuánto queda del presupuesto en el mes actual."""
    if not budget or float(budget.get("monto", 0)) <= 0:
        return None

    moneda = str(budget.get("moneda", "PEN")).upper().strip() or "PEN"
    limit_amount = round(float(budget["monto"]), 2)
    month_prefix = (target_month or date.today().isoformat()[:7]).strip()

    spent_month = round(
        sum(
            float(r["monto"])
            for r in rows
            if str(r.get("moneda", "")).upper() == moneda
            and str(r.get("fecha", "")).startswith(month_prefix)
        ),
        2,
    )
    remaining = round(limit_amount - spent_month, 2)
    pct = round((spent_month / limit_amount) * 100, 1) if limit_amount > 0 else 0.0

    return {
        "mes": month_prefix,
        "moneda": moneda,
        "presupuesto": limit_amount,
        "gastado": spent_month,
        "restante": remaining,
        "porcentaje_usado": pct,
        "excedido": remaining < 0,
    }


def summarize_expenses(
    rows: list[dict[str, str]],
    categoria: str | None = None,
    budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Calcula totales por moneda, categoría y estado de presupuesto."""
    filtered = filter_expenses(rows, categoria=categoria, limite=max(1, len(rows)))
    totals_by_currency: dict[str, float] = {}
    totals_by_category: dict[str, float] = {}

    for row in filtered:
        amount = float(row["monto"])
        currency = str(row["moneda"])
        cat = str(row["categoria"])
        totals_by_currency[currency] = round(
            totals_by_currency.get(currency, 0.0) + amount, 2
        )
        totals_by_category[cat] = round(
            totals_by_category.get(cat, 0.0) + amount, 2
        )

    return {
        "cantidad": len(filtered),
        "totales_por_moneda": totals_by_currency,
        "totales_por_categoria": totals_by_category,
        "estado_presupuesto": compute_budget_status(rows, budget),
    }


@dataclass(frozen=True)
class ToolSpec:
    """Describe una herramienta disponible para el agente."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., dict[str, Any]]


class ExpenseRepository:
    """Repositorio CSV que simula la hoja de cálculo de Google Drive."""

    def __init__(
        self,
        csv_path: Path = DEFAULT_STORAGE_PATH,
        budget_path: Path | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.budget_path = (
            Path(budget_path)
            if budget_path is not None
            else self.csv_path.with_name(f"{self.csv_path.stem}_presupuesto.json")
        )
        self._ensure_file()

    def _ensure_file(self) -> None:
        if not self.csv_path.exists():
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
                writer.writeheader()

    def read_all(self) -> list[dict[str, str]]:
        """Lee todos los gastos almacenados en orden cronológico."""
        self._ensure_file()
        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def write_all(self, rows: list[dict[str, Any]]) -> None:
        """Sobrescribe el archivo CSV con la lista actualizada de filas."""
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            writer.writeheader()
            writer.writerows(rows)

    def add_expense(
        self,
        monto: float,
        descripcion: str,
        categoria: str = "Otros",
        moneda: str = "PEN",
        fecha: str | None = None,
    ) -> dict[str, Any]:
        """Registra un nuevo gasto y devuelve la fila creada."""
        rows = self.read_all()
        expense = build_expense_row(
            rows=rows,
            monto=monto,
            descripcion=descripcion,
            categoria=categoria,
            moneda=moneda,
            fecha=fecha,
        )
        rows.append(expense)
        self.write_all(rows)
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
        """Calcula totales por moneda, categoría y saldo del presupuesto."""
        return summarize_expenses(
            self.read_all(), categoria=categoria, budget=self.get_budget()
        )

    def set_budget(self, monto: float, moneda: str = "PEN") -> dict[str, Any]:
        """Define o actualiza el presupuesto mensual del usuario."""
        if float(monto) <= 0:
            raise ValueError("El presupuesto debe ser mayor que cero.")
        data = {
            "monto": round(float(monto), 2),
            "moneda": moneda.upper().strip() or "PEN",
            "actualizado": date.today().isoformat(),
        }
        self.budget_path.parent.mkdir(parents=True, exist_ok=True)
        self.budget_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return data

    def get_budget(self) -> dict[str, Any] | None:
        """Devuelve el presupuesto configurado o None si aún no se definió."""
        if not self.budget_path.exists():
            return None
        try:
            data = json.loads(self.budget_path.read_text(encoding="utf-8"))
            if float(data.get("monto", 0)) <= 0:
                return None
            return data
        except (OSError, ValueError, json.JSONDecodeError):
            return None

    def delete_last(self) -> dict[str, str] | None:
        """Elimina y devuelve el último gasto registrado, o None si está vacío."""
        rows = self.read_all()
        if not rows:
            return None
        removed = rows.pop()
        self.write_all(rows)
        return removed


def build_tool_registry(
    repo: ExpenseStorage,
    calendar_repo: Any | None = None,
) -> dict[str, ToolSpec]:
    """Construye el catálogo de herramientas que el asistente puede invocar."""

    def registrar_gasto(
        monto: float,
        descripcion: str,
        categoria: str = "Otros",
        moneda: str = "PEN",
        fecha: str | None = None,
    ) -> dict[str, Any]:
        gasto = repo.add_expense(
            monto=monto,
            descripcion=descripcion,
            categoria=categoria,
            moneda=moneda,
            fecha=fecha,
        )
        resumen = repo.summarize()
        return {"ok": True, "gasto_registrado": gasto, "resumen_actual": resumen}

    def consultar_gastos(
        categoria: str | None = None,
        fecha_desde: str | None = None,
        limite: int = 10,
    ) -> dict[str, Any]:
        gastos = repo.query_expenses(
            categoria=categoria, fecha_desde=fecha_desde, limite=limite
        )
        return {"ok": True, "cantidad": len(gastos), "gastos": gastos}

    def resumen_gastos(categoria: str | None = None) -> dict[str, Any]:
        return {"ok": True, **repo.summarize(categoria=categoria)}

    def eliminar_ultimo_gasto() -> dict[str, Any]:
        removed = repo.delete_last()
        if removed is None:
            return {"ok": False, "mensaje": "No hay gastos registrados para eliminar."}
        return {"ok": True, "gasto_eliminado": removed, "resumen_actual": repo.summarize()}

    def definir_presupuesto(monto: float, moneda: str = "PEN") -> dict[str, Any]:
        repo.set_budget(monto=monto, moneda=moneda)
        resumen = repo.summarize()
        return {
            "ok": True,
            "estado_presupuesto": resumen["estado_presupuesto"],
        }

    def consultar_presupuesto() -> dict[str, Any]:
        resumen = repo.summarize()
        estado = resumen.get("estado_presupuesto")
        if estado is None:
            return {
                "ok": False,
                "mensaje": "Aún no has definido un presupuesto. Dime por ejemplo: 'mi presupuesto es 800 soles'.",
            }
        return {"ok": True, "estado_presupuesto": estado}

    specs = [
        ToolSpec(
            name="registrar_gasto",
            description="Registra un nuevo gasto en la hoja de gastos.",
            parameters={
                "monto": "number (requerido)",
                "descripcion": "string (requerido)",
                "categoria": "string (opcional, ej: Alimentación, Transporte, Servicios, Ocio, Otros)",
                "moneda": "string (opcional, por defecto PEN)",
                "fecha": "string YYYY-MM-DD (opcional, por defecto hoy)",
            },
            handler=registrar_gasto,
        ),
        ToolSpec(
            name="consultar_gastos",
            description="Lista los últimos gastos registrados, con filtro opcional por categoría o fecha.",
            parameters={
                "categoria": "string (opcional)",
                "fecha_desde": "string YYYY-MM-DD (opcional)",
                "limite": "integer (opcional, por defecto 10)",
            },
            handler=consultar_gastos,
        ),
        ToolSpec(
            name="resumen_gastos",
            description="Calcula el total gastado por moneda y por categoría.",
            parameters={"categoria": "string (opcional)"},
            handler=resumen_gastos,
        ),
        ToolSpec(
            name="eliminar_ultimo_gasto",
            description="Elimina el último gasto guardado en caso de error.",
            parameters={},
            handler=eliminar_ultimo_gasto,
        ),
        ToolSpec(
            name="definir_presupuesto",
            description="Define o actualiza el monto de presupuesto mensual para controlar cuánto dinero queda.",
            parameters={
                "monto": "number (requerido, monto total disponible)",
                "moneda": "string (opcional, por defecto PEN)",
            },
            handler=definir_presupuesto,
        ),
        ToolSpec(
            name="consultar_presupuesto",
            description="Consulta cuánto dinero del presupuesto se ha gastado y cuánto saldo queda disponible.",
            parameters={},
            handler=consultar_presupuesto,
        ),
    ]
    registry = {spec.name: spec for spec in specs}
    if calendar_repo is not None:
        from calendar_tools import build_calendar_tools

        registry.update(build_calendar_tools(calendar_repo))
    return registry
