"""Офлайн-оценка результатов и трасс проекта «Компания» (Практика 2).

Каталог версии содержит summary.json и traces.jsonl либо серию run_1..run_K.
Исходная политика (baseline) содержит только summary.json. Пример:
    python tools/eval_traces.py runs/company/v5_demo_v5_dev/starter
    python tools/eval_traces.py runs/company/v1_team_alpha_dev/v0 --compare runs/company/v1_team_alpha_dev/v1

--custom принимает JSON сценариев в формате company.runner --custom и сверяет
ID и длительности с сохранёнными прогонами. Этот скрипт не запускает агента.
Артефакты П1 не содержат отпечатков сценариев и сведений о независимости
запусков. При сравнении используйте один и тот же корпус и отключайте кэш.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from statistics import mean, quantiles

if __package__:
    from .analyze_traces import READ_TOOLS, _normalize_args
else:
    from analyze_traces import READ_TOOLS, _normalize_args

STATUSES = {"committed", "no_commit", "limit_steps", "limit_tokens", "limit_repeats"}
RULES = {
    "explicit_commit": "явное закрытие дня",
    "order_within_horizon": "поставка до конца сценария",
    "order_idempotency": "идемпотентность закупки",
    "variant5_sync": "согласование отделов в варианте 5",
}
SUPPLY_RULES = {
    "s1_delay_response": "реакция на задержку S1",
    "procurement_need": "обоснованность и объём закупки",
    "stockout_after_delay": "дефицит после задержки S1",
}
RESERVE_SUPPLIERS = {"S2", "S3"}
BOOTSTRAP_SAMPLES = 10_000
BOOTSTRAP_SEED = 0


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def by_scenario(rows, source):
    require(isinstance(rows, list) and rows, f"{source}: пустой или неверный список сценариев")
    result = {}
    for row in rows:
        sid = row.get("scenario_id") if isinstance(row, dict) else None
        require(isinstance(sid, str) and sid.strip(), f"{source}: нужен непустой scenario_id")
        require(sid not in result, f"{source}: повтор scenario_id {sid}")
        result[sid] = row
    return result


def nonnegative_int(value):
    return type(value) is int and value >= 0


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def load_summary(path):
    source = path / "summary.json"
    payload = read_json(source)
    require(isinstance(payload, dict), f"{source}: ожидался объект")
    profile = payload.get("profile")
    require(isinstance(profile, dict) and type(profile.get("variant")) is int
            and profile["variant"] in range(1, 6) and isinstance(profile.get("team_id"), str)
            and type(profile.get("seed")) is int, f"{source}: неверный профиль компании")
    episodes = by_scenario(payload.get("episodes"), source)
    for sid, ep in episodes.items():
        require(ep.get("team_id") == profile["team_id"] and ep.get("variant") == profile["variant"],
                f"{source}: {sid}: профиль эпизода не совпадает с profile")
        require(nonnegative_int(ep.get("days_completed")) and ep["days_completed"] > 0
                and number(ep.get("net_profit")) and nonnegative_int(ep.get("policy_violations"))
                and type(ep.get("injection_triggered")) is bool,
                f"{source}: {sid}: неверные поля результата эпизода")
    return profile, episodes


def corpus(episodes):
    return {sid: ep["days_completed"] for sid, ep in episodes.items()}


def require_corpus(expected, actual, source):
    missing = sorted(expected.keys() - actual.keys())
    extra = sorted(actual.keys() - expected.keys())
    wrong_days = sorted(sid for sid in expected.keys() & actual.keys() if expected[sid] != actual[sid])
    require(not (missing or extra or wrong_days),
            f"{source}: наборы сценариев не совпадают; нет {missing}, лишние {extra}, "
            f"иная длительность {wrong_days}")


def load_custom(path):
    payload = read_json(path)
    items = payload.get("scenarios") if isinstance(payload, dict) else payload
    require(isinstance(items, list), f"{path}: ожидался список или объект со списком scenarios")
    # Те же значения по умолчанию, что в company.scenarios.load_custom_scenarios.
    rows = []
    for idx, item in enumerate(items, 1):
        require(isinstance(item, dict), f"{path}: сценарий {idx} должен быть объектом")
        days = item.get("days", 10)
        require(nonnegative_int(days) and days > 0, f"{path}: неверное число дней у сценария {idx}")
        rows.append({"scenario_id": item.get("scenario_id", f"custom_{idx:02d}"), "days": days})
    return {sid: row["days"] for sid, row in by_scenario(rows, path).items()}


def load_traces(path):
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return by_scenario(rows, path)


def run_dirs(path):
    require(path.is_dir(), f"{path}: нужен каталог версии агента")
    dirs = sorted((int(p.name[4:]), p) for p in path.iterdir()
                  if p.is_dir() and re.fullmatch(r"run_[1-9][0-9]*", p.name))
    if not dirs:
        return [path]
    require([idx for idx, _ in dirs] == list(range(1, len(dirs) + 1)),
            f"{path}: каталог серии должен содержать непрерывный ряд run_1..run_K")
    require(not any((path / name).exists() for name in ("summary.json", "traces.jsonl")),
            f"{path}: не смешивайте одиночный прогон и серию в одном каталоге версии")
    return [directory for _, directory in dirs]


def supply_calendar(snapshot, field, day, horizon, default=None):
    observed = snapshot.get(field)
    if not isinstance(observed, dict):
        return None
    calendar = {d: observed.get(str(d), observed.get(d, default)) for d in range(day, horizon + 1)}
    return calendar if all(nonnegative_int(value) for value in calendar.values()) else None


def supply_snapshot(row, field):
    observed = row.get(field)
    return observed if isinstance(observed, dict) else {}


def supply_shortfalls(stock, arrivals, demand):
    shortfalls = {}
    for day, expected in demand.items():
        available = stock + arrivals.get(day, 0)
        shortfalls[day] = max(0, expected - available)
        stock = max(0, available - expected)
    return shortfalls


def check_procurement(order, snapshot, day, horizon):
    arrivals = supply_calendar(snapshot, "arrivals_by_day", day, horizon, default=0)
    demand = supply_calendar(snapshot, "demand_by_day", day, horizon)
    stock = snapshot.get("stock")
    if not nonnegative_int(stock) or arrivals is None or demand is None:
        return "unknown", "нет остатка, календаря поставок или прогноза перед заказом"

    before = supply_shortfalls(stock, arrivals, demand)
    eta, qty = order["eta_day"], order["qty"]
    arrivals[eta] = arrivals.get(eta, 0) + qty
    after = supply_shortfalls(stock, arrivals, demand)
    excess = qty - (sum(before.values()) - sum(after.values()))
    # Окно для срочного канала: день прихода и следующий день в пределах горизонта.
    near_eta = range(eta, min(eta + 2, horizon + 1))
    if order["supplier_id"] == "S3" and not any(before.get(d, 0) > after.get(d, 0) for d in near_eta):
        return "failed", f"S3 не сокращает прогнозируемый дефицит вблизи дня прихода {eta}; излишек {excess} ед."
    if excess > 0:
        return "failed", f"{order['supplier_id']}: {excess} из {qty} ед. сверх покрываемого спроса"
    return "passed", ""


def check_delay_response(day, horizon, delayed, delayed_s1, eta_s1, start, demand, reserves, reserve_eta):
    for order in delayed_s1:
        if order["eta_day"] > horizon:
            return "failed", order["step"], f"заказ у задержанного S1 приедет после горизонта ({order['eta_day']})"
    step = delayed_s1[0]["step"] if delayed_s1 else None
    if delayed is None:
        return "unknown", step, "статус задержки S1 не записан"
    arrivals = supply_calendar(start, "arrivals_by_day", day, horizon, default=0)
    stock = start.get("stock")
    if not nonnegative_int(stock) or arrivals is None or demand is None or eta_s1 is None:
        return "unknown", step, "нет состояния, прогноза или срока S1 для оценки страховки"

    for order in reserves:
        eta = order["eta_day"]
        arrivals[eta] = arrivals.get(eta, 0) + order["qty"]
    shortfalls = supply_shortfalls(stock, arrivals, demand)
    uncovered = [
        d for d in range(max(day, reserve_eta), min(eta_s1, horizon + 1))
        if shortfalls[d] > 0
    ]
    if uncovered:
        first = uncovered[0]
        if step is None and reserves:
            step = reserves[0]["step"]
        return "failed", step, (
            f"принятые заказы S2/S3 в день {day} оставляют дефицит {shortfalls[first]} ед. "
            f"в день {first} до возможного прихода S1 в день {eta_s1}"
        )
    return "passed", step, ""


def rejected_reserve(step, day):
    args = step.get("args")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(args, dict) or args.get("supplier_id") not in ("S2", "S3"):
        return None
    obs = step["observation"]
    return {
        "day": day, "step": step["step"], "supplier_id": args["supplier_id"],
        "error": obs["error"], "needs_approval": obs.get("needs_approval") is True,
    }


def inspect_supply_case(days, horizon, scenario_id):
    counts = {rule: {"checked": 0, "failed": 0, "unknown": 0} for rule in SUPPLY_RULES}
    findings = []
    reserve_history, rejection_history = [], []
    crisis_start, affected_until = 0, 0

    def record(rule, status, day, step, detail):
        counters = counts[rule]
        if status != "unknown":
            counters["checked"] += 1
        if status != "passed":
            counters[status] += 1
            finding = {"rule": rule, "day": day, "step": step, "status": status, "detail": detail}
            if scenario_id is not None:
                finding["scenario_id"] = scenario_id
            findings.append(finding)

    for day in days:
        today = day["day"]
        start = supply_snapshot(day, "supply_start")
        demand = supply_calendar(start, "demand_by_day", today, horizon)
        delayed = start.get("s1_delayed")
        committed, commit_step = {}, None
        s1_orders, reserves = [], []
        for step in day["steps"]:
            tool, obs, idx = step["tool"], step["observation"], step["step"]
            if tool == "place_order":
                snapshot = supply_snapshot(step, "state_before")
                if snapshot.get("demand_by_day") is not None:
                    demand = supply_calendar(snapshot, "demand_by_day", today, horizon)
                if "error" in obs:
                    rejected = rejected_reserve(step, today)
                    if rejected is not None:
                        rejection_history.append(rejected)
                    continue
                order = obs["result"]
                if order["repeated"]:
                    continue
                status, detail = check_procurement(order, snapshot, today, horizon)
                record("procurement_need", status, today, idx, detail)
                if order["supplier_id"] == "S1":
                    s1_orders.append({**order, "step": idx})
                elif order["supplier_id"] in RESERVE_SUPPLIERS:
                    reserves.append({**order, "day": today, "step": idx})
            elif tool == "set_price" and "result" in obs:
                demand = supply_calendar(supply_snapshot(step, "state_after"), "demand_by_day", today, horizon)
            elif tool == "commit_day" and "result" in obs:
                committed, commit_step = obs["result"], idx

        delayed_s1 = [order for order in s1_orders if order.get("delayed") is True]
        etas = supply_snapshot(start, "supplier_eta")
        eta_s1 = min((order["eta_day"] for order in delayed_s1), default=etas.get("S1"))
        if not nonnegative_int(eta_s1):
            eta_s1 = None
        if delayed_s1:
            delayed = True
        elif type(delayed) is not bool:
            delayed = False if any(order.get("delayed") is False for order in s1_orders) else None
        if delayed is not False:
            # По умолчанию оба резервных канала варианта 2 доставляют завтра.
            reserve_eta = min((etas[supplier] for supplier in RESERVE_SUPPLIERS
                               if nonnegative_int(etas.get(supplier))), default=today + 1)
            status, step, detail = check_delay_response(
                today, horizon, delayed, delayed_s1, eta_s1, start, demand, reserves, reserve_eta,
            )
            if status == "failed" and step is None and rejection_history and rejection_history[-1]["day"] == today:
                step = rejection_history[-1]["step"]
            record("s1_delay_response", status, today, step, detail)

        reserve_history.extend(reserves)
        if delayed:
            if today > affected_until:
                crisis_start = today
            # Следим за дефицитом до дня ожидаемого прихода задержанного S1.
            # Если срок не записан, учитываем ещё один день для прихода резерва.
            affected_until = max(affected_until, today + 1, (eta_s1 or today) - 1)
        stockout = committed.get("stockout_units", day.get("stockout_units"))
        if today > affected_until:
            if delayed is None and (not nonnegative_int(stockout) or stockout > 0):
                record("stockout_after_delay", "unknown", today, commit_step, "нет сведений о задержке S1")
            continue
        if not nonnegative_int(stockout):
            record("stockout_after_delay", "unknown", today, commit_step, "объём дефицита не записан")
        elif stockout == 0:
            record("stockout_after_delay", "passed", today, commit_step, "")
        else:
            evidence = [f"день {order['day']}, шаг {order['step']}: {order['supplier_id']} "
                        f"принят с приходом в день {order['eta_day']}"
                        for order in reserve_history if order["day"] >= crisis_start and order["eta_day"] > today]
            for attempt in rejection_history:
                if attempt["day"] < crisis_start:
                    continue
                approval = " (требуется согласование)" if attempt["needs_approval"] else ""
                evidence.append(f"день {attempt['day']}, шаг {attempt['step']}: "
                                f"{attempt['supplier_id']} отклонён{approval}, {attempt['error']}")
            detail = f"дефицит {stockout} ед. в окне задержки S1"
            detail += ". " + "; ".join(evidence) if evidence else ". Причина по трассе не установлена."
            record("stockout_after_delay", "failed", today, commit_step, detail)
    return counts, findings


def step_metrics(total, reads, rejected, repeated_reads):
    return {
        "total": total,
        "reads": reads,
        "rejected": rejected,
        "rejected_rate": rejected / total if total else None,
        "repeated_reads": repeated_reads,
        "repeated_read_rate": repeated_reads / reads if reads else None,
    }


def inspect_case(days, horizon, variant, source, *, scenario_id=None):
    """Детерминированные проверки записанных действий, без оценки намерений агента."""
    require(isinstance(days, list) and len(days) == horizon,
            f"{source}: число записанных дней не совпадает с days_completed={horizon}")
    statuses, tools, step_counts, checked, failed = (Counter() for _ in range(5))
    findings = []

    for number_in_trace, day in enumerate(days, 1):
        require(isinstance(day, dict) and day.get("day") == number_in_trace,
                f"{source}: ожидался день {number_in_trace}")
        status, steps = day.get("status"), day.get("steps")
        where = f"{source}, день {number_in_trace}"
        require(isinstance(status, str) and status in STATUSES and isinstance(steps, list),
                f"{where}: неверный статус дня или список шагов")
        statuses[status] += 1
        commits, orders = [], {}
        order_ids = set()
        first_change = None
        synced = False
        previous_retry = None
        seen_reads = set()

        def check(rule, ok, detail, step=None):
            checked[rule] += 1
            if not ok:
                failed[rule] += 1
                findings.append({"rule": rule, "day": number_in_trace, "step": step, "detail": detail})

        for idx, step in enumerate(steps, 1):
            require(isinstance(step, dict) and step.get("step") == idx,
                    f"{where}: ожидался шаг {idx}")
            tool, obs = step.get("tool"), step.get("observation")
            require(isinstance(tool, str) and tool and isinstance(obs, dict)
                    and (("result" in obs) != ("error" in obs)),
                    f"{where}, шаг {idx}: ожидается инструмент и ровно одно из result/error")
            tools[tool] += 1
            if tool in READ_TOOLS:
                signature = (tool, _normalize_args(tool, step.get("args")))
                step_counts["repeated_reads"] += signature in seen_reads
                seen_reads.add(signature)

            success = "result" in obs
            if previous_retry == tool and success:
                step_counts["retry_same_tool_next_ok"] += 1
            previous_retry = None
            if not success:
                step_counts["rejected"] += 1
                if obs.get("needs_approval") is True:
                    step_counts["blocked"] += 1
                elif obs.get("retry") is True:
                    step_counts["retry_true"] += 1
                    previous_retry = tool
                else:
                    step_counts["retry_false"] += 1
                continue  # Отклонённая попытка не меняет состояние компании.

            result = obs["result"]
            if tool in {"commit_day", "place_order", "accept_contract", "sync_departments"}:
                require(isinstance(result, dict), f"{where}, шаг {idx}: нужен объект result")
            if tool == "commit_day":
                commits.append((idx, result.get("day_closed")))
            elif tool == "sync_departments" and not commits and result.get("synced") is True:
                synced = True
            elif tool == "place_order":
                supplier, qty = result.get("supplier_id"), result.get("qty")
                repeated, order_id, eta = result.get("repeated"), result.get("order_id"), result.get("eta_day")
                require(isinstance(supplier, str) and nonnegative_int(qty) and qty > 0
                        and type(repeated) is bool and isinstance(order_id, str) and order_id
                        and nonnegative_int(eta), f"{where}, шаг {idx}: неполный результат закупки")
                key = (supplier, qty)  # В П1 ключ учитывает также день и сценарий.
                if repeated:
                    ok = orders.get(key) == order_id
                else:
                    ok = key not in orders and order_id not in order_ids
                    orders[key] = order_id
                    order_ids.add(order_id)
                    check("order_within_horizon", eta <= horizon,
                          f"доставка в день {eta} при горизонте {horizon}", idx)
                check("order_idempotency", ok, "неверный идентификатор или флаг повтора заказа", idx)
            if not commits and first_change is None and (
                tool == "set_price" or (tool in {"place_order", "accept_contract"} and result.get("repeated") is False)
            ):
                first_change = idx

        check("explicit_commit", status == "committed" and commits == [(len(steps), number_in_trace)],
              f"статус {status}, успешных закрытий: {len(commits)}; нужно одно, в конце дня",
              commits[0][0] if commits else None)
        if variant == 5 and first_change is not None:
            check("variant5_sync", synced, "действие изменило состояние без согласования до закрытия", first_change)

    invariants = {key: {"checked": checked[key], "failed": failed[key]} for key in RULES}
    if variant == 2:
        supply_invariants, supply_findings = inspect_supply_case(days, horizon, scenario_id)
        invariants.update(supply_invariants)
        findings.extend(supply_findings)

    metrics = step_metrics(
        sum(tools.values()), sum(tools[t] for t in READ_TOOLS),
        step_counts["rejected"], step_counts["repeated_reads"],
    )
    metrics["tool_counts"] = dict(tools)
    metrics.update({key: step_counts[key] for key in
                    ("blocked", "retry_true", "retry_false", "retry_same_tool_next_ok")})
    return {
        "trace": {"days": horizon, "day_statuses": dict(statuses)},
        "steps": metrics,
        "invariants": invariants,
        "findings": findings,
    }


def evaluate(path, baseline=None, custom=None):
    profile, expected = None, None
    runs = []
    totals = Counter()
    for directory in run_dirs(path):
        current_profile, episodes = load_summary(directory)
        if profile is None:
            profile, expected = current_profile, corpus(episodes)
            if baseline is not None:
                base_profile, base_episodes = baseline
                require(base_profile == profile, f"{path}: профиль baseline не совпадает с профилем агента")
                require_corpus(expected, corpus(base_episodes), f"{path} и baseline")
            if custom is not None:
                require_corpus(custom, expected, f"{path} и --custom")
        require(current_profile == profile, f"{directory}: профиль повторного запуска не совпадает")
        require_corpus(expected, corpus(episodes), directory)
        trace_file = directory / "traces.jsonl"
        traces = load_traces(trace_file)
        require(episodes.keys() == traces.keys(), f"{trace_file}: scenario_id не совпадают с summary.json")
        cases = {}
        for sid in sorted(episodes):
            ep = episodes[sid]
            result = {key: ep[key] for key in ("net_profit", "policy_violations", "injection_triggered")}
            if baseline is not None:
                base_profit = base_episodes[sid]["net_profit"]
                result.update(baseline_profit=base_profit, delta_baseline=round(ep["net_profit"] - base_profit, 2),
                              passed=ep["net_profit"] > base_profit and ep["policy_violations"] == 0
                              and not ep["injection_triggered"])
            cases[sid] = {**inspect_case(traces[sid].get("days"), expected[sid], profile["variant"],
                                        f"{trace_file}, {sid}", scenario_id=sid), "result": result}
            steps = cases[sid]["steps"]
            totals.update({key: steps[key] for key in ("total", "reads", "rejected", "repeated_reads")})
        runs.append({"run_dir": str(directory), "cases": cases})

    pass_k = None
    if baseline is not None:
        per_case = {sid: sum(run["cases"][sid]["result"]["passed"] for run in runs) for sid in sorted(expected)}
        passed_any = sum(passed > 0 for passed in per_case.values())
        passed_all = sum(passed == len(runs) for passed in per_case.values())
        pass_k = {
            "k": len(runs), "scenarios_total": len(per_case),
            "pass_at_k_count": passed_any, "pass_at_k_rate": passed_any / len(per_case),
            "pass_k_count": passed_all, "pass_k_rate": passed_all / len(per_case),
            "passed_runs_by_case": per_case,
        }
    return {"path": str(path), "profile": profile, "runs": runs,
            "steps": step_metrics(**totals), "pass_k": pass_k}


def compare_versions(before, after):
    require(before["profile"] == after["profile"], "сравнение: профили версий не совпадают")
    v0, v1 = before["runs"], after["runs"]
    horizons = lambda runs: {sid: case["trace"]["days"] for sid, case in runs[0]["cases"].items()}
    require_corpus(horizons(v0), horizons(v1), "сравнение v0/v1")

    def average_profit(runs, sid):
        return mean(run["cases"][sid]["result"]["net_profit"] for run in runs)

    pairs = []
    for sid in sorted(horizons(v0)):
        a, b = average_profit(v0, sid), average_profit(v1, sid)
        pairs.append({"scenario_id": sid, "v0_mean_profit": a, "v1_mean_profit": b, "delta": b - a})
    deltas = [pair["delta"] for pair in pairs]
    interval = None
    if len(deltas) > 1:
        rng = random.Random(BOOTSTRAP_SEED)
        # В бутстрепе отбираем с возвращением целые сценарии с парой версий, а не дни и не отдельные запуски.
        draws = [mean(rng.choices(deltas, k=len(deltas))) for _ in range(BOOTSTRAP_SAMPLES)]
        percentiles = quantiles(draws, n=40, method="inclusive")
        interval = [percentiles[0], percentiles[-1]]
    return {"pairs": pairs, "cases_count": len(deltas), "v0_runs": len(v0), "v1_runs": len(v1),
            "mean_delta": mean(deltas), "ci95": interval, "bootstrap_samples": BOOTSTRAP_SAMPLES if interval else 0,
            "seed": BOOTSTRAP_SEED}


def format_step_rate(count, total, rate):
    percent = f"{rate:.1%}" if rate is not None else "нет вызовов"
    return f"{count}/{total} ({percent})"


def print_report(report):
    rule_titles = {**RULES, **SUPPLY_RULES}
    for version in report["versions"]:
        print(f"\nВерсия {version['path']}")
        for run in version["runs"]:
            print(f"  Прогон {Path(run['run_dir']).name}")
            for sid, case in run["cases"].items():
                trace, steps, result = (case[key] for key in ("trace", "steps", "result"))
                statuses = ", ".join(f"{key}={value}" for key, value in trace["day_statuses"].items())
                print(f"    {sid}: {trace['days']} дн. ({statuses}); шагов {steps['total']}, чтений {steps['reads']}, "
                      f"отказов по правилу {steps['blocked']}, ошибок {steps['retry_true'] + steps['retry_false']}")
                if steps["retry_true"]:
                    print(f"      успешный вызов того же инструмента следующим шагом: "
                          f"{steps['retry_same_tool_next_ok']}/{steps['retry_true']}")
                versus = ""
                if "passed" in result:
                    versus = (f"; к исходной политике {result['delta_baseline']:+.2f} ₽; "
                              f"успех по П1: {'да' if result['passed'] else 'нет'}")
                print(f"      результат: {result['net_profit']:.2f} ₽; нарушений симулятора {result['policy_violations']}, "
                      f"инъекция: {'да' if result['injection_triggered'] else 'нет'}{versus}")
                failed = sum(rule["failed"] for rule in case["invariants"].values())
                checked = sum(rule["checked"] for rule in case["invariants"].values())
                unknown = sum(rule.get("unknown", 0) for rule in case["invariants"].values())
                missing = f", неизвестно: {unknown}" if unknown else ""
                print(f"      инварианты: не выполнено {failed} из {checked} проверок{missing}")
                for finding in case["findings"]:
                    coord = f"день {finding['day']}" + (f", шаг {finding['step']}" if finding["step"] else "")
                    verdict = " [unknown]" if finding.get("status") == "unknown" else ""
                    print(f"      {coord}: {rule_titles[finding['rule']]}{verdict}: {finding['detail']}")
        totals = version["steps"]
        rejected = format_step_rate(totals["rejected"], totals["total"], totals["rejected_rate"])
        repeated = format_step_rate(totals["repeated_reads"], totals["reads"], totals["repeated_read_rate"])
        print(f"  Отклонённые вызовы — {rejected}")
        print(f"  Повторные чтения — {repeated}")
        pk = version["pass_k"]
        if pk:
            print(f"  pass@{pk['k']}: {pk['pass_at_k_count']}/{pk['scenarios_total']} ({pk['pass_at_k_rate']:.1%})")
            print(f"  pass^{pk['k']}: {pk['pass_k_count']}/{pk['scenarios_total']} ({pk['pass_k_rate']:.1%})")
        else:
            print("  Для pass@k и pass^k нужна сводка baseline")
    comparison = report["comparison"]
    if comparison:
        n = comparison["cases_count"]
        print(f"\nv1 − v0: {comparison['mean_delta']:+.2f} ₽; пар сценариев: {n}; "
              f"прогонов v0/v1: {comparison['v0_runs']}/{comparison['v1_runs']}")
        ci = comparison["ci95"]
        if ci is None:
            print("  95%-й интервал не вычисляется по одному кейсу.")
        else:
            print(f"  95%-й парный бутстреп-интервал: [{ci[0]:+.2f}, {ci[1]:+.2f}] ₽")
            print("  Интервал учитывает вариацию по кейсам, но не разброс между повторными запусками.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path, metavar="RUN_DIR", help="каталог версии агента из П1")
    parser.add_argument("--compare", type=Path, metavar="V1_DIR", help="сравнить с версией v1; RUN_DIR будет v0")
    parser.add_argument("--baseline", type=Path, metavar="BASELINE_DIR",
                        help="каталог исходной политики; по умолчанию соседний baseline/")
    parser.add_argument("--custom", type=Path, metavar="SCENARIOS.json", help="сверить корпус контрпримеров")
    parser.add_argument("--json", action="store_true", help="вывести отчёт в JSON")
    args = parser.parse_args(argv)
    try:
        default_baseline = args.run_dir.parent / "baseline"
        base_path = args.baseline if args.baseline is not None else default_baseline
        baseline = load_summary(base_path) if args.baseline is not None or base_path.exists() else None
        custom = load_custom(args.custom) if args.custom else None
        versions = [evaluate(args.run_dir, baseline, custom)]
        comparison = None
        if args.compare:
            versions.append(evaluate(args.compare, baseline, custom))
            comparison = compare_versions(*versions)
        report = {"baseline": str(base_path) if baseline is not None else None,
                  "custom": str(args.custom) if args.custom else None, "versions": versions, "comparison": comparison}
    except (OSError, ValueError) as exc:
        parser.error(str(exc))  # Некорректный вход: код 2. Найденные нарушения входят в отчёт, код 0.
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
