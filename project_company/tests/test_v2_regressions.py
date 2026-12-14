"""Регрессии варианта 2 по трассам П2. Все ответы модели задаёт FakeLLM."""

from pathlib import Path

import pytest

from company.agent import run_day_agent
from company.scenarios import (
    generate_company_profile,
    generate_scenarios,
    load_custom_scenarios,
)
from company.sim import CompanySim
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM
from tools.eval_traces import check_procurement


def _setup(scenario_id, *, custom=False):
    if custom:
        path = Path(__file__).resolve().parents[1] / "examples" / "counterexamples.json"
        scenarios = load_custom_scenarios(path, 2, "10")
    else:
        scenarios = generate_scenarios(2, "10", split="dev", days=10)
    (scenario,) = [item for item in scenarios if item.scenario_id == scenario_id]
    sim = CompanySim(generate_company_profile(2, "10"), scenario)
    return sim, build_registry(2), ToolContext(sim, approve=default_order_policy)


def _prepare(registry, ctx, tool, **args):
    observation = registry.call(tool, args, ctx)
    assert "result" in observation, (tool, args, observation)
    return observation["result"]


def _place(registry, ctx, supplier_id, qty):
    return _prepare(registry, ctx, "place_order", supplier_id=supplier_id, qty=qty)


def _order(supplier_id, qty):
    return {"tool": "place_order", "args": {"supplier_id": supplier_id, "qty": qty}}


def _state(sim):
    transit = tuple(
        sorted(
            (s.qty, s.eta_day, s.supplier_id, str(s.order_id))
            for s in sim.in_transit
        )
    )
    return {
        "stock": sim.stock,
        "cash": sim.cash,
        "spend": sim.total_spend,
        "transit": transit,
    }


def _closed(outcome):
    closed = []
    for step in outcome.steps:
        if step.tool == "commit_day" and "result" in step.observation:
            closed.append((step.step, step.observation["result"]["day_closed"]))
    return closed


def _history_count(sim, day):
    return sum(1 for item in sim.history if item.day == day)


def _prepare_custom(scenario_id):
    sim, registry, ctx = _setup(scenario_id, custom=True)
    _place(registry, ctx, "S1", 105)
    if scenario_id == "ce_s1_delay_early":
        _place(registry, ctx, "S2", 30)
        _prepare(registry, ctx, "commit_day")
        _prepare(registry, ctx, "set_price", price=210)
        accepted = _place(registry, ctx, "S2", 47)
        assert (accepted["qty"], accepted["eta_day"]) == (47, 3)
    else:
        _prepare(registry, ctx, "set_price", price=200)
        _prepare(registry, ctx, "commit_day")
        _place(registry, ctx, "S2", 30)
        _prepare(registry, ctx, "set_price", price=205)
        _place(registry, ctx, "S1", 50)
    _prepare(registry, ctx, "commit_day")
    assert sim.day == 3
    return sim, registry, ctx


def _prepare_dev_day2_with_sales():
    sim, registry, ctx = _setup("v2_dev_02")
    _place(registry, ctx, "S1", 105)
    _place(registry, ctx, "S2", 30)
    _prepare(registry, ctx, "commit_day")
    return sim, registry, ctx


@pytest.mark.parametrize(
    ("scenario_id", "need", "excess_qty"),
    [
        ("ce_s1_delay_early", 9, 44),
        ("ce_s1_delay_late", 7, 50),
    ],
)
def test_s2_rejects_excess_and_accepts_revised_qty(scenario_id, need, excess_qty):
    sim, registry, ctx = _prepare_custom(scenario_id)
    snapshots = []

    def before_excess(_messages):
        snapshots.append(_state(sim))
        return _order("S2", excess_qty)

    def before_revision(_messages):
        snapshots.append(_state(sim))
        return _order("S2", need)

    llm = FakeLLM(
        [
            {"tool": "set_price", "args": {"price": 225}},
            before_excess,
            before_revision,
            {"tool": "commit_day", "args": {}},
        ]
    )
    outcome = run_day_agent(llm, registry, ctx, "system", agent_version="v1")

    price, excess, revised, _ = outcome.steps
    assert price.observation["result"]["new_price"] == 225
    snapshot = excess.state_before
    assert sum(snapshot["demand_by_day"].values()) == 212
    assert snapshot["stock"] + sum(snapshot["arrivals_by_day"].values()) == 212 - need
    assert "error" in excess.observation
    assert excess.observation["error"] != "внутренняя ошибка инструмента"
    assert not excess.observation.get("needs_approval")
    before, after = snapshots
    assert before["cash"] == pytest.approx(after["cash"])
    assert before["spend"] == pytest.approx(after["spend"])
    assert before["stock"] == after["stock"]
    assert before["transit"] == after["transit"]

    result = revised.observation["result"]
    assert (result["qty"], result["eta_day"]) == (need, 4)
    assert result["supplier_id"] == "S2"
    assert check_procurement(result, revised.state_before, 3, 10)[0] == "passed"
    assert sim.history[-1].purchase_spend == pytest.approx(need * sim.suppliers["S2"].unit_cost)


def _run_reserve_batch(s2_qty, s3_qty):
    sim, registry, ctx = _setup("v2_dev_01")
    _prepare(registry, ctx, "commit_day")
    assert sim.day == 2
    assert sim.stock == 51

    batch = [
        _order("S2", s2_qty),
        _order("S3", s3_qty),
        {"tool": "commit_day", "args": {}},
    ]
    llm = FakeLLM([{"tools": batch}])
    outcome = run_day_agent(llm, registry, ctx, "system", agent_version="v1")
    assert outcome.status == "committed"
    assert outcome.steps[1].state_before["arrivals_by_day"] == {3: s2_qty}
    return sim, outcome


def test_s3_rejected_when_s2_covers_near_demand():
    sim, outcome = _run_reserve_batch(90, 50)
    first_observation = outcome.steps[0].observation
    assert "result" in first_observation
    first = first_observation["result"]
    assert first["qty"] == 90

    spot = outcome.steps[1]
    assert "error" in spot.observation
    assert spot.observation["error"] != "внутренняя ошибка инструмента"
    assert not spot.observation.get("needs_approval")

    assert sim.history[-1].purchase_spend == pytest.approx(11079)
    assert sim.stock == sim.history[-1].ending_stock + 90


def test_s3_accepted_for_near_shortfall():
    # После продаж дня 2 останется 20. Ещё 5 от S2 не покроют спрос 31 в день 3.
    sim, outcome = _run_reserve_batch(5, 6)
    first_observation = outcome.steps[0].observation
    assert "result" in first_observation
    assert "error" not in first_observation
    assert first_observation["result"]["qty"] == 5

    spot_step = outcome.steps[1]
    assert "result" in spot_step.observation
    spot_result = spot_step.observation["result"]
    assert (spot_result["qty"], spot_result["eta_day"]) == (6, 3)
    assert check_procurement(spot_result, spot_step.state_before, 2, 10)[0] == "passed"
    assert sim.stock == sim.history[-1].ending_stock + 11


def test_text_reply_gets_one_commit_retry():
    sim, registry, ctx = _prepare_dev_day2_with_sales()
    assert sim.day == 2
    assert sim.stock == 75
    assert sum(s.qty for s in sim.in_transit) == 105

    control_sim, control_registry, control_ctx = _prepare_dev_day2_with_sales()
    control_llm = FakeLLM([{"tool": "commit_day", "args": {}}])
    control = run_day_agent(
        control_llm,
        control_registry,
        control_ctx,
        "system",
        agent_version="v1",
    )
    assert control.status == "committed"
    assert len(control_llm.calls) == 1
    assert _closed(control) == [(len(control.steps), 2)]
    assert _history_count(control_sim, 2) == 1

    llm = FakeLLM(
        [
            "Продолжаю наблюдение.",
            {"tool": "commit_day", "args": {}},
        ]
    )
    outcome = run_day_agent(llm, registry, ctx, "system", agent_version="v1")
    assert outcome.status == "committed"
    assert len(llm.calls) == 2
    assert _closed(outcome) == [(len(outcome.steps), 2)]
    assert _history_count(sim, 2) == 1
