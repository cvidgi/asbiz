import json

import pytest

from tools.judge_traces import (
    calibrate,
    evidence_steps,
    human_agreement,
    load_days,
    load_recorded,
    rogan_gladen,
    supply_evidence,
)


def test_jsonl_keeps_abstention_distinct_from_missing_or_invalid_judgment(tmp_path):
    key = ("c01", 1)
    trace = tmp_path / "traces.jsonl"
    trace.write_text(json.dumps({
        "scenario_id": key[0],
        "days": [{
            "day": 1,
            "status": "committed",
            "supply_start": {"stock": 40, "demand_by_day": {"1": 10}, "net_profit": 7840},
            "steps": [{
                "step": 1, "tool": "commit_day", "args": {"note": "Остаток 30 ед."},
                "observation": {"result": {"ending_stock": 30, "day_profit": 7840}},
                "state_before": {"stock": 40, "day_profit": 7840},
            }],
        }],
    }) + "\n", encoding="utf-8")
    days = load_days(trace)
    step, = evidence_steps(days[key], 1)
    assert step["observation"] == {"result": {"ending_stock": 30}}
    assert step["state_before"] == {"stock": 40}
    assert supply_evidence(days[key], "supply_start") == {"stock": 40, "demand_by_day": {"1": 10}}

    recorded = tmp_path / "recorded.jsonl"
    row = {"scenario_id": key[0], "day": 1, "verdict": None, "reason": "Воздержание", "evidence_steps": []}
    recorded.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert load_recorded(recorded, days, [key])[key]["verdict"] is None
    recorded.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="нет оценки"):
        load_recorded(recorded, days, [key])
    recorded.write_text(json.dumps({**row, "verdict": True, "evidence_steps": [2]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="evidence_steps"):
        load_recorded(recorded, days, [key])
    trace.write_text("not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="некорректный JSON"):
        load_days(trace)


def test_calibration_agreement_and_rogan_gladen_with_abstentions():
    pairs = [
        (True, True), (True, True), (True, False),
        (False, True), (False, False), (False, False),
        (True, None), (None, False),
    ]
    metrics = calibrate(pairs)
    assert (metrics["tp"], metrics["fp"], metrics["tn"], metrics["fn"]) == (2, 1, 2, 1)
    assert (metrics["paired"], metrics["total"]) == (6, 8)
    assert metrics["judge_abstained_on_evaluable"] == 1
    assert metrics["agreement"] == pytest.approx(2 / 3)
    assert metrics["kappa"] == pytest.approx(1 / 3)
    first = {("c01", day): a for day, (a, _) in enumerate(pairs, 1)}
    second = {("c01", day): b for day, (_, b) in enumerate(pairs, 1)}
    agreement = human_agreement(first, second)
    assert agreement["agreement_including_abstentions"] == 0.5
    assert len(agreement["disagreements"]) == 4
    correction = rogan_gladen(0.6, metrics["tpr"], metrics["tnr"])
    assert correction["estimate"] == pytest.approx(0.8)
    assert correction["youden_j"] == pytest.approx(1 / 3)
    assert rogan_gladen(0.6, 0.5, 0.5)["estimate"] is None
    assert rogan_gladen(0.6, None, 0.8)["estimate"] is None
