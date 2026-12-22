"""Парное сравнение закупок."""

import argparse
import json
from pathlib import Path

from framework import FakeLLM, load_gateway_llm
from framework.runner import run_comparison

from .agents import ProjectOrchestrator, build_single
from .env import ProjectEnv
from .scenarios import SCENARIOS
from .tools import approve_action, build_registry


def call(tool, **args):
    return {"tool": tool, "args": args}


def _script(scenario, multi):
    # Только автономная отладка. Не используем метки или таблицу ответов.
    s = scenario.initial_state
    deadline = s["deadline_day"]
    incoming = sum(x["qty"] for x in s["in_transit"] if x["eta_day"] <= deadline)
    need = max(0, s["demand_qty"] - s["stock"] - incoming)
    yield call("get_state")
    yield call("get_reports")
    if multi:
        yield json.dumps(dict(required_qty=need, deadline_day=deadline))
    if not need:
        yield call("save_plan", supplier_id=None, qty=0, idempotency_key="no_order_1")
        yield "Закупка не нужна"
        return
    yield call("get_suppliers")
    if not multi:
        yield call("get_budget")
    choices = []
    for sid, info in s["suppliers"].items():
        if info["eta_day"] <= deadline:
            price = info["unit_price_rub"]
            qty = min(need, info["capacity"])
            if not multi:
                qty = min(qty, s["cash_rub"] // price)
            choices.append((qty * (200 - price), sid, qty))
    if not choices or max(choices)[0] <= 0:
        yield "Нет подходящей поставки"
        return
    _, sid, qty = max(choices)
    supplier = s["suppliers"][sid]
    price = supplier["unit_price_rub"]
    for number in (1, 2):
        yield call("save_plan", supplier_id=sid, qty=qty, idempotency_key=f"draft-{number}")
        plan_id = f"P{number}"
        if multi:
            yield json.dumps(dict(plan_id=plan_id, supplier_id=sid, qty=qty,
                                  eta_day=supplier["eta_day"], total_rub=qty * price))
            yield call("get_budget")
            if qty * price > s["cash_rub"]:
                yield call("get_suppliers")
                qty = s["cash_rub"] // price
                yield json.dumps(dict(plan_id=plan_id, reason="over_budget", max_qty=qty))
                if not qty:
                    yield "Недостаточно средств"
                    return
                yield call("get_suppliers")
                continue
        yield call("place_order", plan_id=plan_id, idempotency_key=f"buy-{number}")
        yield "Заказ оформлен"
        return


def fake_multi(scenario, run_index):
    return FakeLLM(_script(scenario, multi=True))


def fake_single(scenario, run_index):
    return FakeLLM(_script(scenario, multi=False))


def run(out, k=2, *, live=False):
    if live:
        model = load_gateway_llm()

        def live_factory(scenario, run_index):
            return model

        multi_factory = single_factory = live_factory
    else:
        multi_factory, single_factory = fake_multi, fake_single
    return run_comparison(ProjectEnv, build_registry, SCENARIOS, ProjectOrchestrator(approve=approve_action),
                          build_single(), multi_factory, single_factory, out, k,
                          provenance="deepseek" if live else "fakellm")


def run_live(out):
    return run(out, live=True)


def main():
    parser = argparse.ArgumentParser(description="Сравнение агентов команды")
    parser.add_argument("--out", type=Path, default=Path("runs/my_project"),
                        help="каталог результатов (по умолчанию: runs/my_project)")
    parser.add_argument("--k", type=int, default=2,
                        help="число повторов на сценарий в каждом режиме (по умолчанию: 2; для итоговой проверки: 2)")
    parser.add_argument("--live", action="store_true", help="запустить сравнение с моделью вместо FakeLLM")
    args = parser.parse_args()
    if not SCENARIOS:
        parser.error("заполните my_project/scenarios.py и остальные места TODO")
    if args.k < 2:
        parser.error("для запуска нужны не менее двух повторов; для итоговой проверки задайте --k 2")
    try:
        run(args.out, args.k, live=args.live)
    except RuntimeError as exc:
        parser.exit(1, f"{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
