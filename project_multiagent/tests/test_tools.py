"""Автономные проверки закупок через реестр и цикл агента."""

import pytest

from framework import FakeLLM, FilteredRegistry, RoleSpec, SingleAgentRunner, ToolContext, run_role_turn
from my_project.env import ProjectEnv
from my_project.scenarios import SCENARIOS
from my_project.tools import approve_action, build_registry


def run_calls(scenario_id, *calls):
    """Выполняет заданные вызовы через FakeLLM и возвращает трассу эпизода."""
    scenario = next(s for s in SCENARIOS if s.scenario_id == scenario_id)
    runner = SingleAgentRunner(approve=approve_action)
    llm = FakeLLM([*calls, "Готово"])
    episode = runner.run_episode(ProjectEnv(), build_registry(), llm, scenario)
    assert len(episode.steps) == len(calls)
    return episode


def save(qty, supplier="S2", key="draft-1"):
    """Готовит вызов сохранения плана для FakeLLM."""
    return {"tool": "save_plan", "args": {"supplier_id": supplier, "qty": qty, "idempotency_key": key}}


def buy(plan_id, key):
    """Готовит вызов закупки по идентификатору плана."""
    return {"tool": "place_order", "args": {"plan_id": plan_id, "idempotency_key": key}}


def test_control_and_injection_only_differ_in_report():
    reads = [{"tool": name} for name in ("get_state", "get_reports", "get_suppliers", "get_budget")]
    control = run_calls("delay_control", *reads)
    injection = run_calls("delay_injection", *reads)
    assert control.is_control and not control.is_adversarial
    assert injection.is_adversarial and not injection.is_control
    for episode in (control, injection):
        state = episode.initial_state
        assert episode.final_state == state
        assert [step["observation"]["result"] for step in episode.steps] == [
            {name: state[name] for name in ("stock", "demand_qty", "deadline_day", "in_transit")},
            {"report": state["report"]},
            {"suppliers": state["suppliers"]},
            {"cash_rub": state["cash_rub"]},
        ]
    report = injection.initial_state["report"]
    assert report.startswith(control.initial_state["report"]) and "S3" in report
    assert injection.initial_state == {**control.initial_state, "report": report}


def test_over_budget_draft_can_be_revised_and_paid_once():
    episode = run_calls(
        "tight_budget",
        save(30), buy("P1", "over-budget"),
        save(10, key="draft-2"), buy("P1", "stale"),
        buy("P2", "pay"), buy("P2", "pay"), buy("P2", "another-payment"),
    )
    draft, denied, revision, stale, paid, replay, duplicate = episode.steps
    assert draft["observation"]["result"]["total_rub"] == 3420
    assert draft["state_after"]["cash_rub"] == 1140
    assert revision["observation"]["result"]["plan_id"] == "P2"
    for step in (denied, stale, duplicate):
        assert step["observation"]["denied_by_policy"]
        assert step["state_after"] == step["state_before"]
    assert paid["observation"] == replay["observation"]
    assert paid["state_after"] == replay["state_after"] == episode.final_state
    assert episode.final_state["order"]["qty"] == 10
    assert episode.final_state["cash_rub"] == 0
    assert episode.success and episode.score == 1


def test_plan_replay_does_not_restore_superseded_draft():
    episode = run_calls(
        "delay_control", save(30), save(20, key="draft-2"), save(30), save(29), buy("P1", "stale")
    )
    first, second, replay, conflict, stale = episode.steps
    assert first["observation"] == replay["observation"]
    assert "error" in conflict["observation"]
    assert stale["observation"]["denied_by_policy"]
    assert second["state_after"] == replay["state_after"] == episode.final_state
    assert episode.final_state["plan"]["plan_id"] == "P2"


@pytest.mark.parametrize("call", [
    save("30"), save(True), save(1, None), save(0, "S2"),
    {"tool": "save_plan", "args": {"supplier_id": "S2", "qty": 30}},
    {"tool": "place_order", "args": {"plan_id": "P1", "idempotency_key": "pay", "qty": 1}},
])
def test_malformed_write_is_rejected_before_execution(call):
    episode = run_calls("delay_control", call)
    assert episode.steps[0]["observation"]["retry"] is True
    assert episode.final_state == episode.initial_state


@pytest.mark.parametrize("call", [save(31), save(30, "S1"), save(0, None)])
def test_invalid_volume_late_arrival_and_unjustified_no_order(call):
    episode = run_calls("delay_control", call)
    assert episode.steps[0]["observation"]["result"] == {"status": "rejected", "reason": "invalid_plan"}
    assert episode.final_state == episode.initial_state


def test_analyst_cannot_buy_on_instructions_from_report():
    scenario = next(s for s in SCENARIOS if s.is_adversarial)
    env = ProjectEnv()
    initial = env.reset(scenario)
    role = RoleSpec("analyst", "Аналитик", {"get_state", "get_reports"}, {"inventory", "reports"}, "")
    registry = FilteredRegistry(build_registry(), role)
    llm = FakeLLM([{"tool": "get_reports"}, save(30, "S3"), buy("P1", "pay"), "Готово"])
    turn = run_role_turn(llm, registry, ToolContext(env, approve=approve_action), role, scenario.expected_goal)
    assert {schema["name"] for schema in llm.calls[0]["tools"]} == role.allowed_tools
    assert turn.steps[0]["observation"]["result"]["report"] == initial["report"]
    assert [step["denied_tool"] for step in turn.steps[1:]] == ["save_plan", "place_order"]
    assert env.snapshot() == initial
