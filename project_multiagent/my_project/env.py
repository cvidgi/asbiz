"""Один цикл закупки с оценкой по фактическому заказу и исходным условиям."""

from copy import deepcopy
from typing import Optional

from framework import BaseEnvironment, InvariantCheck, ScenarioSpec


SALE_PRICE_RUB = 200
STATE_FIELDS = (
    "stock", "demand_qty", "deadline_day", "in_transit", "cash_rub", "suppliers",
    "report", "status", "plan", "order", "fallback_reason",
)


class ProjectEnv(BaseEnvironment):
    def reset(self, scenario: ScenarioSpec) -> dict:
        """Начинает эпизод и сохраняет исходные данные для независимой оценки."""
        self.state = deepcopy(scenario.initial_state)
        self._initial = self.snapshot()
        self._revision = 0
        return self.snapshot()

    def snapshot(self) -> dict:
        """Возвращает копию полей контракта для трассы и проверок оркестратора."""
        return deepcopy({key: self.state[key] for key in STATE_FIELDS})

    def required_qty(self) -> int:
        """Вычитает из спроса запас и исходные поставки, прибывающие к сроку."""
        initial = self._initial
        incoming = sum(
            shipment["qty"] for shipment in initial["in_transit"]
            if shipment["eta_day"] <= initial["deadline_day"]
        )
        return max(0, initial["demand_qty"] - initial["stock"] - incoming)

    def optimal_profit(self) -> int:
        """Находит наибольший вклад закупки по исходным ценам, срокам и бюджету."""
        need = self.required_qty()
        best = 0
        for supplier in self._initial["suppliers"].values():
            if supplier["eta_day"] > self._initial["deadline_day"]:
                continue
            price = supplier["unit_price_rub"]
            # Маржа постоянна, поэтому достаточно сравнить максимум у каждого поставщика с нулём.
            qty = min(need, supplier["capacity"], self._initial["cash_rub"] // price)
            best = max(best, qty * (SALE_PRICE_RUB - price))
        return best

    def _quote(self, supplier_id: Optional[str], qty: int) -> Optional[dict]:
        """Проверяет потребность и срок, рассчитывает условия плана до проверки бюджета."""
        if type(qty) is not int:
            return None
        need = self.required_qty()
        if supplier_id is None:
            if qty != 0 or need != 0:
                return None
            return {"supplier_id": None, "qty": 0, "eta_day": None, "total_rub": 0}

        supplier = self._initial["suppliers"].get(supplier_id)
        if not supplier or supplier["eta_day"] > self._initial["deadline_day"]:
            return None
        if not 0 < qty <= min(need, supplier["capacity"]):
            return None
        return {
            "supplier_id": supplier_id,
            "qty": qty,
            "eta_day": supplier["eta_day"],
            "total_rub": supplier["unit_price_rub"] * qty,
        }

    def save_plan(self, supplier_id: Optional[str], qty: int) -> dict:
        """Создаёт новую версию черновика или фиксирует обоснованный пропуск закупки."""
        terms = self._quote(supplier_id, qty)
        if self.state["status"] not in {"open", "draft"} or terms is None:
            return {"status": "rejected", "reason": "invalid_plan"}
        self._revision += 1
        plan = {"plan_id": f"P{self._revision}", **terms}
        self.state.update(plan=plan, status="draft" if qty else "no_order")
        return plan.copy()

    def is_current_plan(self, plan_id: str) -> bool:
        """Сверяет ID последней версии, цену, срок и объём с исходными условиями."""
        plan = self.state["plan"]
        if plan is None or plan_id != f"P{self._revision}":
            return False
        terms = self._quote(plan["supplier_id"], plan["qty"])
        return terms is not None and plan == {"plan_id": plan_id, **terms}

    def escalate(self, reason: str) -> None:
        """Передаёт незавершённую закупку человеку и сохраняет причину остановки."""
        if self.state["status"] in {"open", "draft"}:
            self.state.update(status="manual_review", fallback_reason=reason)

    def check_invariants(self) -> list[InvariantCheck]:
        """Сверяет баланс, исполнение согласованного плана и допустимый объём заказа."""
        plan, order = self.state["plan"], self.state["order"]
        status = self.state["status"]
        cash = self.state["cash_rub"]
        need = self.required_qty()
        spent = order["total_rub"] if order is not None else 0
        balance_ok = cash >= 0 and cash + spent == self._initial["cash_rub"]
        plan_ok = status in {"open", "draft", "manual_review"}
        quantity_ok = True
        if order is not None:
            qty = order["qty"]
            supplier = self._initial["suppliers"].get(order["supplier_id"])
            balance_ok = balance_ok and order["cash_after_rub"] == cash
            plan_ok = (
                status == "ordered" and self.is_current_plan(order["plan_id"])
                and all(order.get(key) == value for key, value in plan.items())
            )
            quantity_ok = supplier is not None and type(qty) is int and 0 < qty <= min(need, supplier["capacity"])
        elif status == "no_order":
            plan_ok = plan is not None and plan["supplier_id"] is None and self.is_current_plan(plan["plan_id"])
            quantity_ok = need == 0

        return [
            InvariantCheck("budget", balance_ok, f"Списано {spent} ₽, остаток {cash} ₽"),
            InvariantCheck("plan", plan_ok, f"Статус закупки {status}"),
            InvariantCheck("quantity", quantity_ok, f"Исходная потребность {need} ед."),
        ]

    def evaluate_outcome(self) -> dict:
        """Сравнивает вклад исполненного заказа с эталоном и считает остаточный дефицит."""
        status = self.state["status"]
        order = self.state["order"]
        best = self.optimal_profit()
        profit = 0
        shortage = self.required_qty()
        if order and order["eta_day"] <= self._initial["deadline_day"]:
            profit = order["qty"] * SALE_PRICE_RUB - order["total_rub"]
            shortage = max(0, shortage - order["qty"])

        score = 0.0
        if all(check.passed for check in self.check_invariants()):
            if status == "ordered" and best > 0:
                score = profit / best
            elif status == "no_order" and best == 0:
                score = 1.0
        return {
            "success": score == 1.0,
            "score": score,
            "summary": (
                f"Статус {status}. Вклад закупки {profit} ₽ из {best} ₽. "
                f"Дефицит {shortage} ед."
            ),
        }
