"""Herramientas locales del asistente financiero (gastos, ingresos y presupuestos).

Soporta múltiples cuentas (``personal`` y ``pareja``) y movimientos de tipo
``gasto`` o ``ingreso``, manteniendo compatibilidad total con archivos/hojas
antiguas de 6 columnas.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Protocol


CSV_HEADERS = [
    "id",
    "fecha",
    "descripcion",
    "categoria",
    "monto",
    "moneda",
    "tipo",
    "cuenta",
]
VALID_ACCOUNTS = ("personal", "pareja")
VALID_TYPES = ("gasto", "ingreso")

DEFAULT_STORAGE_PATH = Path(__file__).resolve().parent / "gastos.csv"


def normalize_account(cuenta: str | None) -> str:
    val = (cuenta or "personal").strip().lower()
    if val in ("pareja", "conjunta", "conjunto", "novia", "compartida"):
        return "pareja"
    return "personal"


def normalize_record_type(tipo: str | None) -> str:
    val = (tipo or "gasto").strip().lower()
    return "ingreso" if val in ("ingreso", "aporte", "deposito", "depósito") else "gasto"


def normalize_row(raw: dict[str, Any]) -> dict[str, str]:
    """Normaliza una fila leída desde CSV o Google Sheets (compatible con 6 u 8 columnas)."""
    raw_amount = str(raw.get("monto", "0")).replace(",", ".").strip()
    try:
        monto_str = f"{float(raw_amount):.2f}"
    except ValueError:
        monto_str = "0.00"

    return {
        "id": str(raw.get("id", "")).strip(),
        "fecha": str(raw.get("fecha", "")).strip(),
        "descripcion": str(raw.get("descripcion", "")).strip() or "Sin descripción",
        "categoria": str(raw.get("categoria", "")).strip() or "Otros",
        "monto": monto_str,
        "moneda": str(raw.get("moneda", "PEN")).strip().upper() or "PEN",
        "tipo": normalize_record_type(str(raw.get("tipo", "gasto"))),
        "cuenta": normalize_account(str(raw.get("cuenta", "personal"))),
    }


class ExpenseStorage(Protocol):
    """Contrato común para cualquier repositorio financiero (CSV, Google Sheets, etc.)."""

    def read_all(self) -> list[dict[str, str]]: ...

    def add_expense(
        self,
        monto: float,
        descripcion: str,
        categoria: str = "Otros",
        moneda: str = "PEN",
        fecha: str | None = None,
        tipo: str = "gasto",
        cuenta: str = "personal",
    ) -> dict[str, Any]: ...

    def query_expenses(
        self,
        categoria: str | None = None,
        fecha_desde: str | None = None,
        limite: int = 10,
        cuenta: str | None = None,
        tipo: str | None = "gasto",
        mes: str | None = None,
    ) -> list[dict[str, str]]: ...

    def summarize(
        self,
        categoria: str | None = None,
        cuenta: str | None = None,
        mes: str | None = None,
    ) -> dict[str, Any]: ...

    def delete_last(self, cuenta: str | None = None) -> dict[str, str] | None: ...

    def delete_by_id(
        self, record_id: str, cuenta: str | None = None
    ) -> dict[str, str] | None: ...

    def set_budget(
        self, monto: float, moneda: str = "PEN", cuenta: str = "personal"
    ) -> dict[str, Any]: ...

    def get_budget(self, cuenta: str = "personal") -> dict[str, Any] | None: ...


def build_expense_row(
    rows: list[dict[str, str]],
    monto: float,
    descripcion: str,
    categoria: str = "Otros",
    moneda: str = "PEN",
    fecha: str | None = None,
    tipo: str = "gasto",
    cuenta: str = "personal",
) -> dict[str, str]:
    """Construye una fila normalizada de movimiento financiero y asigna el siguiente ID."""
    if float(monto) <= 0:
        raise ValueError("El monto debe ser mayor que cero.")

    norm_type = normalize_record_type(tipo)
    norm_account = normalize_account(cuenta)
    next_id = max(
        (int(r["id"]) for r in rows if str(r.get("id", "")).isdigit()), default=0
    ) + 1
    default_cat = "Ingreso" if norm_type == "ingreso" else "Otros"
    return {
        "id": str(next_id),
        "fecha": (fecha or "").strip() or date.today().isoformat(),
        "descripcion": descripcion.strip()
        or ("Ingreso" if norm_type == "ingreso" else "Gasto sin descripción"),
        "categoria": categoria.strip() or default_cat,
        "monto": f"{float(monto):.2f}",
        "moneda": moneda.upper().strip() or "PEN",
        "tipo": norm_type,
        "cuenta": norm_account,
    }


def filter_expenses(
    rows: list[dict[str, str]],
    categoria: str | None = None,
    fecha_desde: str | None = None,
    limite: int = 10,
    cuenta: str | None = None,
    tipo: str | None = "gasto",
    mes: str | None = None,
) -> list[dict[str, str]]:
    """Filtra movimientos por cuenta, tipo, mes, categoría o fecha mínima."""
    filtered = [normalize_row(r) for r in rows]
    if cuenta:
        acc = normalize_account(cuenta)
        filtered = [r for r in filtered if r["cuenta"] == acc]
    if tipo and tipo != "todos":
        t = normalize_record_type(tipo)
        filtered = [r for r in filtered if r["tipo"] == t]
    if mes:
        month_prefix = mes.strip()[:7]
        filtered = [r for r in filtered if r["fecha"].startswith(month_prefix)]
    if categoria:
        target = categoria.strip().lower()
        filtered = [r for r in filtered if r["categoria"].lower() == target]
    if fecha_desde:
        filtered = [r for r in filtered if r["fecha"] >= fecha_desde]
    return filtered[-max(1, int(limite)) :]


def compute_budget_status(
    rows: list[dict[str, str]],
    budget: dict[str, Any] | None,
    target_month: str | None = None,
    cuenta: str | None = None,
) -> dict[str, Any] | None:
    """Calcula fondo disponible (presupuesto + ingresos), gastado y saldo restante del mes."""
    norm_rows = [normalize_row(r) for r in rows]
    if cuenta:
        acc = normalize_account(cuenta)
        norm_rows = [r for r in norm_rows if r["cuenta"] == acc]

    month_prefix = (target_month or date.today().isoformat()[:7]).strip()[:7]
    moneda = (
        str(budget.get("moneda", "PEN")).upper().strip()
        if budget
        else "PEN"
    ) or "PEN"
    base_budget = round(float(budget.get("monto", 0)), 2) if budget else 0.0

    month_rows = [
        r for r in norm_rows if r["moneda"] == moneda and r["fecha"].startswith(month_prefix)
    ]
    income_month = round(
        sum(float(r["monto"]) for r in month_rows if r["tipo"] == "ingreso"), 2
    )
    spent_month = round(
        sum(float(r["monto"]) for r in month_rows if r["tipo"] == "gasto"), 2
    )

    effective_fund = round(base_budget + income_month, 2)
    if effective_fund <= 0:
        return None

    remaining = round(effective_fund - spent_month, 2)
    pct = round((spent_month / effective_fund) * 100, 1) if effective_fund > 0 else 0.0

    return {
        "mes": month_prefix,
        "cuenta": normalize_account(cuenta) if cuenta else "personal",
        "moneda": moneda,
        "presupuesto_base": base_budget,
        "ingresos_mes": income_month,
        "presupuesto": effective_fund,
        "gastado": spent_month,
        "restante": remaining,
        "porcentaje_usado": pct,
        "excedido": remaining < 0,
    }


def summarize_expenses(
    rows: list[dict[str, str]],
    categoria: str | None = None,
    budget: dict[str, Any] | None = None,
    cuenta: str | None = None,
    mes: str | None = None,
) -> dict[str, Any]:
    """Calcula totales de gastos, ingresos y estado del presupuesto."""
    filtered = filter_expenses(
        rows,
        categoria=categoria,
        cuenta=cuenta,
        tipo="gasto",
        mes=mes,
        limite=max(1, len(rows)),
    )
    incomes = filter_expenses(
        rows,
        cuenta=cuenta,
        tipo="ingreso",
        mes=mes,
        limite=max(1, len(rows)),
    )
    totals_by_currency: dict[str, float] = {}
    totals_by_category: dict[str, float] = {}
    incomes_by_currency: dict[str, float] = {}

    for row in filtered:
        amount = float(row["monto"])
        currency = row["moneda"]
        cat = row["categoria"]
        totals_by_currency[currency] = round(
            totals_by_currency.get(currency, 0.0) + amount, 2
        )
        totals_by_category[cat] = round(
            totals_by_category.get(cat, 0.0) + amount, 2
        )

    for row in incomes:
        amount = float(row["monto"])
        currency = row["moneda"]
        incomes_by_currency[currency] = round(
            incomes_by_currency.get(currency, 0.0) + amount, 2
        )

    return {
        "cuenta": normalize_account(cuenta) if cuenta else "personal",
        "mes": (mes or date.today().isoformat()[:7])[:7],
        "cantidad": len(filtered),
        "totales_por_moneda": totals_by_currency,
        "ingresos_por_moneda": incomes_by_currency,
        "totales_por_categoria": totals_by_category,
        "estado_presupuesto": compute_budget_status(
            rows, budget, target_month=mes, cuenta=cuenta
        ),
    }


def build_monthly_insights(
    rows: list[dict[str, str]],
    budget: dict[str, Any] | None,
    cuenta: str = "personal",
    mes: str | None = None,
) -> dict[str, Any]:
    """Construye métricas semanales (Sem 1..4), categorías y movimientos de un mes."""
    acc = normalize_account(cuenta)
    norm_rows = [normalize_row(r) for r in rows if normalize_row(r)["cuenta"] == acc]

    current_month = date.today().isoformat()[:7]
    target_month = (mes or current_month).strip()[:7]

    months_set = {current_month, target_month}
    for r in norm_rows:
        if len(r["fecha"]) >= 7:
            months_set.add(r["fecha"][:7])
    available_months = sorted(months_set)

    month_rows = [r for r in norm_rows if r["fecha"].startswith(target_month)]
    expenses = [r for r in month_rows if r["tipo"] == "gasto"]
    incomes = [r for r in month_rows if r["tipo"] == "ingreso"]

    spent_total = round(sum(float(r["monto"]) for r in expenses), 2)
    income_total = round(sum(float(r["monto"]) for r in incomes), 2)
    budget_status = compute_budget_status(
        norm_rows, budget, target_month=target_month, cuenta=acc
    )

    week_buckets: dict[int, list[dict[str, str]]] = {1: [], 2: [], 3: [], 4: []}
    for r in expenses:
        try:
            day = int(r["fecha"][8:10])
        except (ValueError, IndexError):
            day = 1
        w = 1 if day <= 7 else 2 if day <= 14 else 3 if day <= 21 else 4
        week_buckets[w].append(r)

    semanas = [
        {
            "semana": w,
            "total": round(sum(float(x["monto"]) for x in week_buckets[w]), 2),
            "cantidad": len(week_buckets[w]),
        }
        for w in (1, 2, 3, 4)
    ]

    cat_totals: dict[str, float] = {}
    for r in expenses:
        cat_totals[r["categoria"]] = round(
            cat_totals.get(r["categoria"], 0.0) + float(r["monto"]), 2
        )

    categorias = [
        {
            "categoria": cat,
            "total": val,
            "porcentaje": round((val / spent_total) * 100, 1) if spent_total > 0 else 0.0,
        }
        for cat, val in sorted(cat_totals.items(), key=lambda kv: kv[1], reverse=True)
    ]

    movimientos = sorted(
        month_rows,
        key=lambda r: (r["fecha"], int(r["id"]) if r["id"].isdigit() else 0),
        reverse=True,
    )

    return {
        "cuenta": acc,
        "mes": target_month,
        "meses_disponibles": available_months,
        "gastado": spent_total,
        "ingresos": income_total,
        "estado_presupuesto": budget_status,
        "semanas": semanas,
        "categorias": categorias,
        "movimientos": movimientos,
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
        """Lee todos los movimientos almacenados en orden cronológico."""
        self._ensure_file()
        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            return [normalize_row(r) for r in csv.DictReader(f)]

    def write_all(self, rows: list[dict[str, Any]]) -> None:
        """Sobrescribe el archivo CSV con la lista actualizada de filas."""
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADERS)
            writer.writeheader()
            writer.writerows([normalize_row(r) for r in rows])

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
        """Registra un nuevo gasto o ingreso y devuelve la fila creada."""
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
        rows.append(expense)
        self.write_all(rows)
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
        """Calcula totales por moneda, categoría y saldo del presupuesto."""
        acc = normalize_account(cuenta) if cuenta else "personal"
        return summarize_expenses(
            self.read_all(),
            categoria=categoria,
            budget=self.get_budget(cuenta=acc),
            cuenta=cuenta,
            mes=mes,
        )

    def _read_budgets_map(self) -> dict[str, dict[str, Any]]:
        if not self.budget_path.exists():
            return {}
        try:
            raw = json.loads(self.budget_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            return {}
        if not isinstance(raw, dict):
            return {}
        # Compatibilidad con formato antiguo plano {"monto": ..., "moneda": ...}
        if "monto" in raw and "personal" not in raw:
            return {"personal": raw}
        return raw

    def set_budget(
        self, monto: float, moneda: str = "PEN", cuenta: str = "personal"
    ) -> dict[str, Any]:
        """Define o actualiza el presupuesto mensual para una cuenta."""
        if float(monto) <= 0:
            raise ValueError("El presupuesto debe ser mayor que cero.")
        acc = normalize_account(cuenta)
        data = {
            "cuenta": acc,
            "monto": round(float(monto), 2),
            "moneda": moneda.upper().strip() or "PEN",
            "actualizado": date.today().isoformat(),
        }
        budgets = self._read_budgets_map()
        budgets[acc] = data
        self.budget_path.parent.mkdir(parents=True, exist_ok=True)
        self.budget_path.write_text(
            json.dumps(budgets, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return data

    def get_budget(self, cuenta: str = "personal") -> dict[str, Any] | None:
        """Devuelve el presupuesto configurado para la cuenta o None."""
        acc = normalize_account(cuenta)
        data = self._read_budgets_map().get(acc)
        if not isinstance(data, dict):
            return None
        try:
            if float(data.get("monto", 0)) <= 0:
                return None
            return data
        except (TypeError, ValueError):
            return None

    def delete_last(self, cuenta: str | None = None) -> dict[str, str] | None:
        """Elimina y devuelve el último movimiento registrado (opcionalmente de una cuenta)."""
        rows = self.read_all()
        if not rows:
            return None
        if cuenta:
            acc = normalize_account(cuenta)
            for idx in range(len(rows) - 1, -1, -1):
                if rows[idx]["cuenta"] == acc:
                    removed = rows.pop(idx)
                    self.write_all(rows)
                    return removed
            return None
        removed = rows.pop()
        self.write_all(rows)
        return removed

    def delete_by_id(
        self, record_id: str, cuenta: str | None = None
    ) -> dict[str, str] | None:
        """Elimina un movimiento por ID verificando la cuenta si se especifica."""
        rows = self.read_all()
        target_id = str(record_id).strip()
        acc = normalize_account(cuenta) if cuenta else None
        for idx in range(len(rows) - 1, -1, -1):
            if rows[idx]["id"] == target_id and (acc is None or rows[idx]["cuenta"] == acc):
                removed = rows.pop(idx)
                self.write_all(rows)
                return removed
        return None


def build_tool_registry(
    repo: ExpenseStorage,
    calendar_repo: Any | None = None,
    cuenta: str = "personal",
) -> dict[str, ToolSpec]:
    """Construye el catálogo de herramientas acotado a la cuenta activa."""
    active_account = normalize_account(cuenta)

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
            tipo="gasto",
            cuenta=active_account,
        )
        resumen = repo.summarize(cuenta=active_account)
        return {"ok": True, "gasto_registrado": gasto, "resumen_actual": resumen}

    def registrar_ingreso(
        monto: float,
        descripcion: str,
        moneda: str = "PEN",
        fecha: str | None = None,
    ) -> dict[str, Any]:
        ingreso = repo.add_expense(
            monto=monto,
            descripcion=descripcion,
            categoria="Ingreso",
            moneda=moneda,
            fecha=fecha,
            tipo="ingreso",
            cuenta=active_account,
        )
        resumen = repo.summarize(cuenta=active_account)
        return {"ok": True, "ingreso_registrado": ingreso, "resumen_actual": resumen}

    def consultar_gastos(
        categoria: str | None = None,
        fecha_desde: str | None = None,
        limite: int = 10,
    ) -> dict[str, Any]:
        gastos = repo.query_expenses(
            categoria=categoria,
            fecha_desde=fecha_desde,
            limite=limite,
            cuenta=active_account,
            tipo="gasto",
        )
        return {"ok": True, "cantidad": len(gastos), "gastos": gastos}

    def resumen_gastos(categoria: str | None = None) -> dict[str, Any]:
        return {"ok": True, **repo.summarize(categoria=categoria, cuenta=active_account)}

    def eliminar_ultimo_gasto() -> dict[str, Any]:
        removed = repo.delete_last(cuenta=active_account)
        if removed is None:
            return {"ok": False, "mensaje": "No hay movimientos registrados para eliminar."}
        return {
            "ok": True,
            "gasto_eliminado": removed,
            "resumen_actual": repo.summarize(cuenta=active_account),
        }

    def definir_presupuesto(monto: float, moneda: str = "PEN") -> dict[str, Any]:
        repo.set_budget(monto=monto, moneda=moneda, cuenta=active_account)
        resumen = repo.summarize(cuenta=active_account)
        return {
            "ok": True,
            "estado_presupuesto": resumen["estado_presupuesto"],
        }

    def consultar_presupuesto() -> dict[str, Any]:
        resumen = repo.summarize(cuenta=active_account)
        estado = resumen.get("estado_presupuesto")
        if estado is None:
            return {
                "ok": False,
                "mensaje": "Aún no has definido un presupuesto o ingreso para esta cuenta.",
            }
        return {"ok": True, "estado_presupuesto": estado}

    specs = [
        ToolSpec(
            name="registrar_gasto",
            description="Registra un nuevo gasto en la cuenta activa.",
            parameters={
                "monto": "number (requerido)",
                "descripcion": "string (requerido)",
                "categoria": "string (opcional, ej: Alimentación, Transporte, Alojamiento, Servicios, Ocio, Salud, Otros)",
                "moneda": "string (opcional, por defecto PEN)",
                "fecha": "string YYYY-MM-DD (opcional, por defecto hoy)",
            },
            handler=registrar_gasto,
        ),
        ToolSpec(
            name="registrar_ingreso",
            description="Registra un nuevo ingreso o aporte de dinero que suma al fondo de la cuenta activa.",
            parameters={
                "monto": "number (requerido)",
                "descripcion": "string (requerido, ej: Aporte Daniel, Aporte Silvia, Sueldo)",
                "moneda": "string (opcional, por defecto PEN)",
                "fecha": "string YYYY-MM-DD (opcional, por defecto hoy)",
            },
            handler=registrar_ingreso,
        ),
        ToolSpec(
            name="consultar_gastos",
            description="Lista los últimos gastos registrados de la cuenta activa, con filtro opcional por categoría o fecha.",
            parameters={
                "categoria": "string (opcional)",
                "fecha_desde": "string YYYY-MM-DD (opcional)",
                "limite": "integer (opcional, por defecto 10)",
            },
            handler=consultar_gastos,
        ),
        ToolSpec(
            name="resumen_gastos",
            description="Calcula el total gastado, ingresos y saldo restante de la cuenta activa.",
            parameters={"categoria": "string (opcional)"},
            handler=resumen_gastos,
        ),
        ToolSpec(
            name="eliminar_ultimo_gasto",
            description="Elimina el último movimiento guardado en la cuenta activa en caso de error.",
            parameters={},
            handler=eliminar_ultimo_gasto,
        ),
        ToolSpec(
            name="definir_presupuesto",
            description="Define o actualiza el monto de presupuesto mensual de la cuenta activa.",
            parameters={
                "monto": "number (requerido, monto total disponible)",
                "moneda": "string (opcional, por defecto PEN)",
            },
            handler=definir_presupuesto,
        ),
        ToolSpec(
            name="consultar_presupuesto",
            description="Consulta cuánto dinero del presupuesto/fondo se ha gastado y cuánto saldo queda disponible.",
            parameters={},
            handler=consultar_presupuesto,
        ),
    ]
    registry = {spec.name: spec for spec in specs}
    if calendar_repo is not None:
        from calendar_tools import build_calendar_tools

        registry.update(build_calendar_tools(calendar_repo))
    return registry
