"""Проверки прав независимо от предметной среды."""
from dataclasses import replace
from types import SimpleNamespace

from pydantic import BaseModel

from framework import FakeLLM, FilteredRegistry, Registry, ToolContext, run_role_turn
from my_project.agents import ANALYST, BUYER, LOGISTICIAN, build_single


def test_permissions():
    assert ANALYST.allowed_tools == {"get_state", "get_reports"}
    assert LOGISTICIAN.allowed_tools == {"get_suppliers", "save_plan"}
    assert BUYER.allowed_tools == {"get_suppliers", "get_budget", "place_order"}
    assert ANALYST.allowed_scopes == {"inventory", "reports"}
    assert LOGISTICIAN.allowed_scopes == {"suppliers", "planning"}
    assert BUYER.allowed_scopes == {"suppliers", "finance", "procurement"}


def test_scope_denied_even_with_tool_name():
    registry = Registry()
    state = {"cash_rub": 5000}
    ctx = ToolContext(SimpleNamespace(snapshot=state.copy))

    class Args(BaseModel):
        plan_id: str

    @registry.tool("place_order", "Покупка", Args, scope="procurement")
    def buy(ctx, args):
        state["cash_rub"] = 0

    role = replace(BUYER, allowed_scopes={"finance"})
    llm = FakeLLM([{"tool": "place_order", "args": {"plan_id": "P1"}}, "Стоп"])
    turn = run_role_turn(llm, FilteredRegistry(registry, role), ctx, role, "Проверка")
    assert llm.calls[0]["tools"] == []
    assert turn.steps[0]["denied_role"] == "buyer"
    assert state == turn.steps[0]["state_before"] == {"cash_rub": 5000}


def test_common_limits():
    from my_project.agents import ProjectOrchestrator
    from my_project.tools import approve_action

    single, multi = build_single(), ProjectOrchestrator(approve=approve_action)
    assert single.approve is multi.approve is approve_action
    for runner in (single, multi):
        assert (runner.max_steps, runner.max_tokens, runner.max_repeats) == (24, 16000, 2)
    assert multi.max_rounds == 2 and all(r.max_steps == 4 for r in multi.roles)
