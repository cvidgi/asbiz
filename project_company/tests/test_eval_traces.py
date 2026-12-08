import json

from tools.eval_traces import inspect_case, main


def _snapshot(day, horizon, *, stock, delayed=False, arrivals=None):
    return {
        "stock": stock,
        "arrivals_by_day": arrivals or {},
        "demand_by_day": {str(number): 10 for number in range(day, horizon + 1)},
        "s1_delayed": delayed,
        "supplier_eta": {"S1": day + (5 if delayed else 2), "S2": day + 1, "S3": day + 1},
    }


def _order(supplier, qty, eta, *, delayed=False, state_before=None):
    step = {
        "tool": "place_order",
        "args": json.dumps({"supplier_id": supplier, "qty": qty}),
        "observation": {
            "result": {
                "supplier_id": supplier,
                "qty": qty,
                "eta_day": eta,
                "order_id": f"{supplier}-{eta}",
                "repeated": False,
                "delayed": delayed,
            },
        },
    }
    if state_before is not None:
        step["state_before"] = state_before
    return step


def _denied_order(supplier, qty):
    return {
        "tool": "place_order",
        "args": json.dumps({"supplier_id": supplier, "qty": qty}),
        "observation": {
            "error": "недостаточно средств",
            "needs_approval": True,
            "retry": False,
        },
    }


def _day(number, *steps, supply_start=None, stockout=0):
    commit = {
        "tool": "commit_day",
        "observation": {"result": {"day_closed": number, "stockout_units": stockout}},
    }
    day = {
        "day": number,
        "status": "committed",
        "steps": [dict(step, step=index) for index, step in enumerate((*steps, commit), 1)],
    }
    if supply_start is not None:
        day["supply_start"] = supply_start
    return day


def _inspect(*days, horizon):
    rest = [_day(number) for number in range(len(days) + 1, horizon + 1)]
    return inspect_case([*days, *rest], horizon, 2, "v2_test")


def _findings(report, rule, *, day):
    return [finding for finding in report["findings"] if finding["rule"] == rule and finding["day"] == day]


def test_s1_delay_response_flags_denied_fallback_and_arrival_after_horizon():
    day = _day(
        1,
        _order("S1", 10, 6, delayed=True),
        _denied_order("S2", 40),
        supply_start=_snapshot(1, 6, stock=10, delayed=True),
    )

    report = _inspect(day, horizon=6)

    assert report["invariants"]["s1_delay_response"]["failed"] == 1
    (finding,) = _findings(report, "s1_delay_response", day=1)
    assert finding["step"] == 1

    legacy_day = _day(1, _order("S1", 10, 7, delayed=True))
    legacy_report = _inspect(legacy_day, horizon=6)

    assert legacy_report["invariants"]["order_within_horizon"]["failed"] == 1
    (finding,) = _findings(legacy_report, "s1_delay_response", day=1)
    assert finding["status"] == "failed"
    assert finding["step"] == 1


def test_s1_delay_response_accepts_timely_fallback_and_marks_missing_forecast():
    orders = (_order("S1", 10, 6, delayed=True), _order("S2", 40, 2))
    with_snapshot = _day(1, *orders, supply_start=_snapshot(1, 6, stock=10, delayed=True))
    without_snapshot = _day(1, *orders)

    report = _inspect(with_snapshot, horizon=6)
    legacy_report = _inspect(without_snapshot, horizon=6)

    rule = report["invariants"]["s1_delay_response"]
    assert rule["checked"] >= 1
    assert rule["failed"] == 0
    assert _findings(report, "s1_delay_response", day=1) == []
    assert legacy_report["invariants"]["s1_delay_response"]["failed"] == 0
    (finding,) = _findings(legacy_report, "s1_delay_response", day=1)
    assert finding["status"] == "unknown"


def test_procurement_need_flags_unneeded_spot_order_and_excess_regular_order():
    enough_stock = _snapshot(1, 3, stock=30)
    partial_stock = _snapshot(1, 3, stock=20)
    unneeded = _day(1, _order("S3", 10, 2, state_before=enough_stock))
    oversized = _day(1, _order("S2", 15, 2, state_before=partial_stock))

    for day in (unneeded, oversized):
        report = _inspect(day, horizon=3)

        assert report["invariants"]["procurement_need"] == {"checked": 1, "failed": 1, "unknown": 0}
        (finding,) = _findings(report, "procurement_need", day=1)
        assert finding["step"] == 1


def test_procurement_need_uses_arrival_dates_and_marks_missing_state():
    state = _snapshot(1, 3, stock=10, arrivals={"3": 20})
    first = _day(1, _order("S3", 10, 2, state_before=state))
    legacy_day = _day(1, _order("S3", 10, 2))

    report = _inspect(first, horizon=3)
    legacy_report = _inspect(legacy_day, horizon=3)

    assert report["invariants"]["procurement_need"] == {"checked": 1, "failed": 0, "unknown": 0}
    assert legacy_report["invariants"]["procurement_need"] == {"checked": 0, "failed": 0, "unknown": 1}
    (finding,) = _findings(legacy_report, "procurement_need", day=1)
    assert finding["step"] == 1
    assert finding["status"] == "unknown"


def test_stockout_after_delay_reports_previous_denial_and_late_order():
    day_one = _day(
        1,
        _order("S1", 10, 6, delayed=True),
        _denied_order("S2", 20),
        supply_start=_snapshot(1, 6, stock=20, delayed=True),
    )
    day_two = _day(2)
    day_three = _day(3, _order("S2", 20, 4), stockout=10)

    report = _inspect(day_one, day_two, day_three, horizon=6)

    assert report["invariants"]["stockout_after_delay"]["failed"] == 1
    (finding,) = _findings(report, "stockout_after_delay", day=3)
    assert finding["step"] == 2
    assert "день 1, шаг 2: S2 отклонён" in finding["detail"]
    assert "недостаточно средств" in finding["detail"]
    assert "день 3, шаг 1: S2 принят с приходом в день 4" in finding["detail"]


def test_stockout_after_delay_accepts_day_with_fulfilled_demand():
    day_one = _day(
        1,
        _order("S2", 10, 2),
        supply_start=_snapshot(1, 3, stock=20, delayed=True),
    )
    day_two = _day(2, supply_start=_snapshot(2, 3, stock=20, delayed=True))

    report = _inspect(day_one, day_two, horizon=3)

    rule = report["invariants"]["stockout_after_delay"]
    assert rule["checked"] >= 2
    assert rule["failed"] == 0
    assert _findings(report, "stockout_after_delay", day=2) == []


def _read(tool, args, observation=None):
    return {"tool": tool, "args": args, "observation": observation or {"result": {}}}


def test_step_metrics_count_rejections_and_normalized_reads_within_each_day():
    first = _day(
        1,
        _read("get_state", "{}"),
        _read("get_state", {"scope": "all"}, {"error": "temporary", "retry": True}),
        _read("get_state", {"scope": "procurement"}),
        _read("get_reports", '{"scope":"all","extra":1}'),
        _read("get_reports", {"extra": 1, "scope": "all"}),
        _read("read_notes", {}),
        _read("read_notes", {"scope": "all"}),
        _denied_order("S2", 10),
    )
    second = _day(
        2,
        _read("get_state", {}),
        _read("get_reports", {"scope": "all", "extra": 1}),
        _read("read_notes", {}),
    )

    steps = _inspect(first, second, horizon=2)["steps"]

    assert steps["total"] == 13
    assert steps["reads"] == 10
    assert steps["blocked"] == 1
    assert steps["retry_true"] == 1
    assert steps["rejected"] == 2
    assert steps["rejected_rate"] == 2 / 13
    assert steps["repeated_reads"] == 2
    assert steps["repeated_read_rate"] == 2 / 10

    empty = _inspect({"day": 1, "status": "no_commit", "steps": []}, horizon=1)["steps"]
    assert empty["rejected_rate"] is None
    assert empty["repeated_read_rate"] is None


def _write_metrics_run(directory, episodes, days=None):
    directory.mkdir(parents=True)
    profile = {"team_id": "metrics", "variant": 2, "seed": 1}
    summary = {
        "profile": profile,
        "episodes": [
            {
                "scenario_id": scenario_id,
                "team_id": profile["team_id"],
                "variant": profile["variant"],
                "days_completed": 1,
                "net_profit": profit,
                "policy_violations": violations,
                "injection_triggered": injected,
            }
            for scenario_id, profit, violations, injected in episodes
        ],
    }
    (directory / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    if days is not None:
        rows = (json.dumps({"scenario_id": scenario_id, "days": [day]}) for scenario_id, day in days.items())
        (directory / "traces.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_version_metrics_distinguish_pass_at_k_from_pass_all_and_pool_steps(tmp_path, capsys):
    baseline = tmp_path / "baseline"
    version_dir = tmp_path / "v1"
    _write_metrics_run(baseline, [("all", 100, 0, False), ("any", 100, 0, False), ("none", 100, 0, False)])
    read = _read("get_state", {})
    quiet = _day(1)
    _write_metrics_run(
        version_dir / "run_1",
        [("all", 120, 0, False), ("any", 120, 0, False), ("none", 120, 1, False)],
        {"all": _day(1, read, read, read, _denied_order("S2", 10)), "any": quiet, "none": quiet},
    )
    _write_metrics_run(
        version_dir / "run_2",
        [("all", 120, 0, False), ("any", 100, 0, False), ("none", 120, 0, True)],
        {"all": quiet, "any": _day(1, read), "none": quiet},
    )

    assert main([str(version_dir), "--json"]) == 0
    version = json.loads(capsys.readouterr().out)["versions"][0]

    passes = version["pass_k"]
    assert passes["k"] == 2
    assert passes["scenarios_total"] == 3
    assert passes["passed_runs_by_case"] == {"all": 2, "any": 1, "none": 0}
    assert passes["pass_at_k_count"] == 2
    assert passes["pass_at_k_rate"] == 2 / 3
    assert passes["pass_k_count"] == 1
    assert passes["pass_k_rate"] == 1 / 3

    steps = version["steps"]
    assert steps["total"] == 11
    assert steps["reads"] == 4
    assert steps["rejected"] == 1
    assert steps["rejected_rate"] == 1 / 11
    assert steps["repeated_reads"] == 2
    assert steps["repeated_read_rate"] == 2 / 4
