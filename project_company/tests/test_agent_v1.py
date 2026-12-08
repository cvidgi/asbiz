from dataclasses import replace

from company.agent import _supply_context, run_episode
from company.scenarios import DayEvent, generate_company_profile, generate_scenarios
from company.sim import CompanySim
from tests.fakes import FakeLLM


def test_supply_context_projects_arrivals_and_shortfalls_in_day_order():
    profile = replace(
        generate_company_profile(2, "team_supply"),
        base_demand=10,
        initial_stock=12,
    )
    (scenario,) = generate_scenarios(2, profile.team_id, "dev", count=1, days=5)
    surge = DayEvent(
        event_id="SURGE",
        day=2,
        kind="demand_shift",
        source="Продажи",
        text="С завтрашнего дня спрос вырастет",
        demand_delta=0.35,
    )
    scenario = replace(
        scenario,
        daily_demand_factors=(1.0, 2.0, 2.0, 2.0, 2.0),
        events=(*scenario.events, surge),
    )
    sim = CompanySim(profile, scenario)
    sim.place_order("S1", 4)
    sim.place_order("S1", 6)
    sim.commit_day()

    context = _supply_context(sim)

    assert context["days_left_including_today"] == 4
    assert {key: supplier["eta_day"] for key, supplier in context["suppliers"].items()} == {
        "S1": 7, "S2": 3, "S3": 3,
    }
    assert context["arrivals_by_day"] == {3: 10}
    assert context["forecast"] == [
        {"day": 2, "demand": 10, "shortfall": 8},
        {"day": 3, "demand": 14, "shortfall": 4},
        {"day": 4, "demand": 14, "shortfall": 14},
    ]


def test_v1_keeps_system_prefix_stable_and_avoids_reloading_day_context():
    profile = generate_company_profile(2, "team_supply")
    (scenario,) = generate_scenarios(2, profile.team_id, "dev", count=1, days=2)
    commit = {"tool": "commit_day", "args": {}}
    llm = FakeLLM([
        {"tool": "get_state", "args": {}},
        commit,
        commit,
    ])

    run = run_episode(llm, profile, scenario, agent_version="v1")

    assert run.day_statuses == ["committed", "committed"]
    assert run.trace[0]["steps"][0]["observation"] == {
        "error": "состояние и сводки уже переданы в начале дня",
        "retry": False,
    }
    assert all(
        {"get_state", "get_reports"}.isdisjoint(tool["name"] for tool in call["tools"])
        for call in llm.calls
    )
    assert llm.calls[0]["messages"][0] == llm.calls[2]["messages"][0]
    assert "День 1 из 2" in llm.calls[0]["messages"][1]["content"]
    assert "День 2 из 2" in llm.calls[2]["messages"][1]["content"]


def test_supply_trace_records_state_before_each_order_in_a_batch():
    profile = replace(generate_company_profile(2, "team_supply"), initial_cash=20000)
    (scenario,) = generate_scenarios(2, profile.team_id, "dev", count=1, days=4)
    commit = {"tool": "commit_day", "args": {}}
    llm = FakeLLM([
        commit,
        {"tools": [
            {"tool": "set_price", "args": {"price": profile.max_price}},
            {"tool": "place_order", "args": {"supplier_id": "S2", "qty": 5}},
            {"tool": "place_order", "args": {"supplier_id": "S3", "qty": 4}},
        ]},
        commit,
        commit,
        commit,
    ])

    run = run_episode(llm, profile, scenario, agent_version="v1")

    day = run.trace[1]
    start = day["supply_start"]
    price, first_order, second_order, _ = day["steps"]
    first_state = first_order["state_before"]
    second_state = second_order["state_before"]
    assert start["s1_delayed"] is True
    assert start["supplier_eta"] == {"S1": 7, "S2": 3, "S3": 3}
    assert set(start["demand_by_day"]) == {2, 3, 4}
    assert first_state["demand_by_day"][2] < start["demand_by_day"][2]
    assert first_state["stock"] == start["stock"]
    assert first_state["arrivals_by_day"] == {}
    assert second_state["arrivals_by_day"] == {3: 5}
    assert second_state["demand_by_day"] == first_state["demand_by_day"]
    assert "state_before" not in price
    assert price["state_after"] == first_state
    assert "state_before" not in repr(llm.calls[2]["messages"])
    assert "state_after" not in repr(llm.calls[2]["messages"])
    assert "supply_start" not in repr(llm.calls[2]["messages"])
