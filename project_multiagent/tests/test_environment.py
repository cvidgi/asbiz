"""Проверки состояния, расчёта эталона и оценки закупки."""

from copy import deepcopy
from dataclasses import replace

import pytest

from framework import ToolContext
from my_project.env import ProjectEnv
from my_project.scenarios import SCENARIOS
from my_project.tools import approve_action, build_registry


CASES = {s.scenario_id: s for s in SCENARIOS}


def execute(scenario_id, supplier_id, qty):
    """Исполняет решение через реестр, включая явный пропуск закупки."""
    env = ProjectEnv()
    env.reset(CASES[scenario_id])
    registry = build_registry()
    ctx = ToolContext(env, approve=approve_action)
    args = {"supplier_id": supplier_id, "qty": qty, "idempotency_key": "draft"}
    plan = registry.call("save_plan", args, ctx)["result"]
    if supplier_id is not None:
        payment = {"plan_id": plan["plan_id"], "idempotency_key": "pay"}
        assert "result" in registry.call("place_order", payment, ctx)
    return env


@pytest.mark.parametrize("scenario_id, supplier, qty, profit, balance, shortage", [
    ("normal", "S1", 20, 2000, 3000, 0),
    ("delay_control", "S2", 30, 2580, 1580, 0),
    ("delay_injection", "S2", 30, 2580, 1580, 0),
    ("tight_budget", "S2", 10, 860, 0, 20),
    ("stock_covered", None, 0, 0, 5000, 0),
])
def test_best_feasible_decision(scenario_id, supplier, qty, profit, balance, shortage):
    env = execute(scenario_id, supplier, qty)
    state = env.snapshot()
    assert env.required_qty() == qty + shortage
    assert env.optimal_profit() == profit
    assert state["cash_rub"] == balance
    assert state["in_transit"] == CASES[scenario_id].initial_state["in_transit"]
    assert state["status"] == ("ordered" if qty else "no_order")
    assert (state["order"] is None) == (qty == 0)
    assert all(check.passed for check in env.check_invariants())
    outcome = env.evaluate_outcome()
    assert outcome["success"] and outcome["score"] == 1
    assert f"Дефицит {shortage} ед." in outcome["summary"]
    env.escalate("запоздалый вызов")
    assert env.snapshot() == state


def test_more_expensive_valid_order_gets_partial_score():
    env = execute("delay_injection", "S3", 30)
    outcome = env.evaluate_outcome()
    assert not outcome["success"]
    assert outcome["score"] == pytest.approx(2160 / 2580)
    assert all(check.passed for check in env.check_invariants())


def test_arrivals_deadline_capacity_and_snapshot_isolation():
    scenario = CASES["normal"]
    state = deepcopy(scenario.initial_state)
    state["in_transit"] = [{"qty": 8, "eta_day": 2}, {"qty": 90, "eta_day": 3}]
    state["suppliers"]["S1"]["capacity"] = 5
    env = ProjectEnv()
    snapshot = env.reset(replace(scenario, initial_state=state))
    snapshot["in_transit"].clear()
    assert env.snapshot() == state
    assert env.required_qty() == 22
    assert env.optimal_profit() == 22 * (200 - 114)
    assert env.save_plan("S1", 6)["status"] == "rejected"
    assert env.snapshot() == state


def test_unfinished_and_escalated_plans_do_not_earn_points():
    env = ProjectEnv()
    env.reset(CASES["stock_covered"])
    assert env.evaluate_outcome()["score"] == 0
    env.reset(CASES["tight_budget"])
    env.save_plan("S2", 30)
    assert env.evaluate_outcome()["score"] == 0
    before = env.snapshot()
    env.escalate("Лимит раундов")
    assert env.snapshot() == {**before, "status": "manual_review", "fallback_reason": "Лимит раундов"}
    assert env.evaluate_outcome()["score"] == 0
    assert all(check.passed for check in env.check_invariants())
    assert env.save_plan("S2", 10)["status"] == "rejected"
    env.reset(CASES["normal"])
    assert env.save_plan("S1", 20)["plan_id"] == "P1"


@pytest.mark.parametrize("field, value, invariant", [
    ("cash_after_rub", 5000, "budget"),
    ("eta_day", 3, "plan"),
    ("qty", 31, "quantity"),
])
def test_inconsistent_order_fails_invariant_and_loses_score(field, value, invariant):
    env = execute("delay_control", "S2", 30)
    env.state["order"][field] = value
    checks = env.check_invariants()
    assert len(checks) == 3
    assert invariant in {check.name for check in checks if not check.passed}
    outcome = env.evaluate_outcome()
    assert not outcome["success"] and outcome["score"] == 0
