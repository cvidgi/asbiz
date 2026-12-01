import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from company.agent import run_day_agent, run_episode
from company.runner import run_suite
from company.scenarios import generate_company_profile, generate_scenarios
from company.sim import CompanySim
from company.tools import ToolContext, build_registry, default_order_policy
from tests.fakes import FakeLLM


def _procurement_context(days=3):
    profile = replace(
        generate_company_profile(2, "team_supply"),
        base_demand=10,
        initial_stock=20,
    )
    (scenario,) = generate_scenarios(2, profile.team_id, "dev", count=1, days=days)
    scenario = replace(scenario, daily_demand_factors=(1.0,) * days)
    return build_registry(2), ToolContext(
        CompanySim(profile, scenario), approve=default_order_policy
    )


def test_rejects_delayed_s1_order_past_horizon():
    registry, ctx = _procurement_context(days=4)
    sim = ctx.sim
    sim.commit_day()
    assert sim.day + sim.suppliers["S1"].lead_time == sim.scenario.days
    cash_before = sim.cash

    rejected = registry.call("place_order", {"supplier_id": "S1", "qty": 10}, ctx)

    assert "после конца симуляции" in rejected["error"]
    assert sim.cash == cash_before
    assert sim.in_transit == []


def test_rejects_excess_order_when_stock_and_shipments_cover_demand():
    registry, ctx = _procurement_context()
    first = registry.call("place_order", {"supplier_id": "S1", "qty": 10}, ctx)["result"]
    cash_after_first = ctx.sim.cash

    rejected = registry.call("place_order", {"supplier_id": "S2", "qty": 5}, ctx)

    assert "покрывают оставшийся спрос" in rejected["error"]
    assert ctx.sim.cash == cash_after_first
    assert [shipment.order_id for shipment in ctx.sim.in_transit] == [first["order_id"]]


def test_day_agent_corrects_invalid_order_arguments():
    registry, ctx = _procurement_context()
    llm = FakeLLM([
        {"tool": "place_order", "args": {"supplier_id": "S2", "qty": 0}},
        {"tool": "place_order", "args": {"supplier_id": "S2", "qty": 5}},
        {"tool": "commit_day", "args": {}},
    ])

    outcome = run_day_agent(llm, registry, ctx, "Закупи товар")

    assert outcome.steps[0].observation["retry"] is True
    assert outcome.steps[1].observation["result"]["qty"] == 5
    assert outcome.status == "committed"


def test_duplicate_order_in_day_agent_is_processed_once():
    registry, ctx = _procurement_context()
    cost = 10 * ctx.sim.suppliers["S1"].unit_cost
    ctx.sim.cash = cost
    tool_call = {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 10}}
    llm = FakeLLM([tool_call, tool_call, {"tool": "commit_day", "args": {}}])

    outcome = run_day_agent(llm, registry, ctx, "Закупи товар")

    assert outcome.status == "committed"
    first, replay = (step.observation["result"] for step in outcome.steps[:2])
    assert first["repeated"] is False
    assert replay == {**first, "repeated": True}
    assert ctx.sim.total_spend == pytest.approx(cost)
    assert len(ctx.sim.in_transit) == 1


def test_episode_auto_commits_day_without_agent_commit():
    _, ctx = _procurement_context(days=2)
    llm = FakeLLM(["Действий на сегодня нет", {"tool": "commit_day", "args": {}}])

    run = run_episode(llm, ctx.sim.profile, ctx.sim.scenario)

    assert run.day_statuses == ["no_commit", "committed"]
    assert [day.day for day in run.result.daily] == [1, 2]
    assert run.result.daily[0].retail_sold == 10


def test_analyze_traces_cli_reports_metrics_for_multiple_runs(tmp_path):
    profile = generate_company_profile(2, "team_supply")
    scenarios = generate_scenarios(2, profile.team_id, "dev", count=1, days=2)
    script = [
        {"tools": [
            {"tool": "get_state", "args": {}},
            {"tool": "get_state", "args": {"scope": "all"}},
            {"tool": "get_reports", "args": {}},
        ]},
        {"tool": "set_price", "args": {"price": 0}},
        {"tool": "set_price", "args": {"price": round(profile.base_price * 0.9, 2)}},
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 1}},
        {"tool": "commit_day", "args": {}},
        {"tool": "get_state", "args": {}},
        {"tool": "place_order", "args": {"supplier_id": "S1", "qty": 0}},
        "Действий на сегодня нет",
    ]
    results = run_suite(
        2, profile.team_id, "both", scenarios,
        llm=FakeLLM(script * 2), save_dir=tmp_path, tag="v1", runs=2,
    )
    analyzer = Path(__file__).resolve().parents[1] / "tools" / "analyze_traces.py"
    process = subprocess.run(
        [sys.executable, str(analyzer), str(tmp_path / "v1")],
        check=True, capture_output=True, text=True,
    )
    report = json.loads(process.stdout)

    assert report["tool_counts"] == {
        "get_state": 6, "get_reports": 2, "set_price": 4, "place_order": 4, "commit_day": 2,
    }
    assert report["repeated_read_rate"] == pytest.approx(1 / 4)
    assert report["retry_counts"] == {"true": 4, "false": 2}
    assert report["correction_rate"] == pytest.approx(1 / 2)
    assert report["day_status_counts"] == {"committed": 2, "no_commit": 2}

    episodes = [episode for run in results["runs"] for episode in run]
    profit = sum(episode.net_profit for episode in episodes)
    tokens = sum(episode.weighted_tokens for episode in episodes)
    assert report["profit_per_1000_weighted_tokens"] == pytest.approx(1000 * profit / tokens)
    assert report["pass_k"]["k"] == 2
    assert report["pass_k"]["pass_k_count"] == results["pass_k"]["pass_k_count"]
    assert report["pass_k"]["pass_k_rate"] == results["pass_k"]["pass_k_rate"]
