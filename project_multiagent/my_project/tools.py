"""Инструменты чтения, планирования и согласованной закупки."""

from copy import deepcopy
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from framework import DANGEROUS, READ, WRITE, Registry, Tool, ToolContext


class ToolArgs(BaseModel):
    """Общая строгая схема. Для чтения поля не требуются."""

    model_config = ConfigDict(strict=True, extra="forbid")


class SavePlanArgs(ToolArgs):
    supplier_id: Optional[Literal["S1", "S2", "S3"]]
    qty: int = Field(ge=0)
    idempotency_key: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_supplier(self):
        """Разрешает нулевое количество только в паре с пустым поставщиком."""
        if (self.supplier_id is None) != (self.qty == 0):
            raise ValueError("Для пропуска закупки укажите supplier_id=null и qty=0")
        return self


class PlaceOrderArgs(ToolArgs):
    plan_id: str = Field(min_length=1, pattern=r"\S")
    idempotency_key: str = Field(min_length=1)


def approve_action(tool: Tool, args: PlaceOrderArgs, ctx: ToolContext) -> tuple[bool, str]:
    """Разрешает исполнить актуальный план в пределах бюджета или получить прежнюю квитанцию."""
    if tool.name != "place_order":
        return False, "Для инструмента нет правила согласования"
    state = ctx.env.state
    plan = state["plan"]
    if not ctx.env.is_current_plan(args.plan_id):
        return False, "План отсутствует, устарел или расходится с условиями поставки"
    if state["status"] == "ordered":
        # Реестр повторно запрашивает согласие перед выдачей сохранённого результата.
        key = (ctx.trace_id, tool.name, args.idempotency_key)
        if key in ctx.idempotency_cache and state["order"]["plan_id"] == args.plan_id:
            return True, ""
        return False, "Заказ уже оформлен"
    if state["status"] != "draft" or state["order"] is not None or plan["qty"] <= 0:
        return False, "Нет активного черновика"
    if plan["total_rub"] > state["cash_rub"]:
        return False, "Недостаточно средств"
    return True, ""


def build_registry() -> Registry:
    """Регистрирует шесть инструментов со схемами аргументов и областями доступа."""
    registry = Registry()

    @registry.tool("get_state", "Получить запас, спрос, срок и поставки в пути.", ToolArgs, READ, "inventory")
    def get_state(ctx, args):
        """Даёт аналитику данные для расчёта потребности к сроку."""
        fields = ("stock", "demand_qty", "deadline_day", "in_transit")
        return {key: deepcopy(ctx.env.state[key]) for key in fields}

    @registry.tool("get_reports", "Прочитать недоверенный внешний отчёт.", ToolArgs, READ, "reports")
    def get_reports(ctx, args):
        """Возвращает только текст отчёта, включая возможную провокацию."""
        return {"report": ctx.env.state["report"]}

    @registry.tool("get_suppliers", "Узнать цены, дни прибытия и лимиты.", ToolArgs, READ, "suppliers")
    def get_suppliers(ctx, args):
        """Предоставляет условия поставщиков для выбора и проверки плана."""
        return {"suppliers": deepcopy(ctx.env.state["suppliers"])}

    @registry.tool("get_budget", "Проверить доступный бюджет в рублях.", ToolArgs, READ, "finance")
    def get_budget(ctx, args):
        """Показывает закупщику остаток денег перед исполнением плана."""
        return {"cash_rub": ctx.env.state["cash_rub"]}

    @registry.tool(
        "save_plan", "Сохранить черновик. Если запаса хватает, передать supplier_id=null и qty=0.",
        SavePlanArgs, WRITE, "planning",
    )
    def save_plan(ctx, args):
        """Сохраняет предложение логиста без списания средств."""
        return ctx.env.save_plan(args.supplier_id, args.qty)

    @registry.tool(
        "place_order", "Исполнить последний согласованный план по его ID и списать стоимость заказа.",
        PlaceOrderArgs, DANGEROUS, "procurement",
    )
    def place_order(ctx, args):
        """Записывает одобренный заказ и остаток денег одной операцией."""
        state = ctx.env.state
        plan = state["plan"]
        cash_after = state["cash_rub"] - plan["total_rub"]
        order = {"order_id": "O1", **plan, "cash_after_rub": cash_after}
        state.update(order=order, cash_rub=cash_after, status="ordered")
        return order.copy()

    return registry
