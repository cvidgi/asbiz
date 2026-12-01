"""Сводка по артефактам одного прогона или каталога с pass^k."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterator


SCOPED_READS = {"get_state", "get_reports"}
READ_TOOLS = SCOPED_READS | {"read_notes"}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_directories(root: Path, pass_k: dict[str, Any] | None) -> list[Path]:
    nested_runs = sorted(path for path in root.glob("run_*") if path.is_dir())
    if nested_runs and pass_k is not None:
        return [root / f"run_{number}" for number in range(1, pass_k["k"] + 1)]
    if (root / "summary.json").is_file() or not nested_runs:
        return [root]
    return nested_runs


def _trace_days(run_dirs: list[Path]) -> Iterator[dict[str, Any]]:
    for run_dir in run_dirs:
        path = run_dir / "traces.jsonl"
        with path.open(encoding="utf-8") as traces:
            for number, line in enumerate(traces, start=1):
                if not line.strip():
                    continue
                try:
                    yield from json.loads(line)["days"]
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc


def _normalize_args(tool: str, args: Any) -> str:
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return args
    if tool in SCOPED_READS and isinstance(args, dict):
        args = {"scope": "all", **args}
    return json.dumps(args, ensure_ascii=False, sort_keys=True)


def _trace_metrics(run_dirs: list[Path]) -> dict[str, Any]:
    tool_counts: Counter[str] = Counter()
    day_status_counts: Counter[str] = Counter()
    retry_counts = {"true": 0, "false": 0}
    repeated_reads = corrected_retries = 0

    for day in _trace_days(run_dirs):
        day_status_counts[day["status"]] += 1
        seen_reads: set[tuple[str, str]] = set()
        pending_retries: dict[str, str] = {}
        for step in day["steps"]:
            tool = step["tool"]
            tool_counts[tool] += 1
            args = _normalize_args(tool, step["args"])

            if tool in READ_TOOLS:
                signature = (tool, args)
                repeated_reads += signature in seen_reads
                seen_reads.add(signature)

            observation = step["observation"]
            retry = observation.get("retry")
            if retry is True:
                retry_counts["true"] += 1
                pending_retries[tool] = args
            elif retry is False:
                retry_counts["false"] += 1
            elif "result" in observation and tool in pending_retries:
                # Успешный вызов сопоставляем с последней ошибкой этого инструмента.
                corrected_retries += args != pending_retries.pop(tool)

    read_calls = sum(tool_counts[tool] for tool in READ_TOOLS)
    return {
        "tool_counts": dict(tool_counts),
        "read_calls": read_calls,
        "repeated_reads": repeated_reads,
        "repeated_read_rate": repeated_reads / read_calls if read_calls else 0.0,
        "retry_counts": retry_counts,
        "corrected_retries": corrected_retries,
        "correction_rate": corrected_retries / retry_counts["true"] if retry_counts["true"] else 0.0,
        "day_status_counts": dict(day_status_counts),
    }


def analyze_traces(root: Path) -> dict[str, Any]:
    pass_k_path = root / "pass_k.json"
    pass_k = _read_json(pass_k_path) if pass_k_path.is_file() else None
    run_dirs = _run_directories(root, pass_k)
    episodes = [
        episode
        for directory in run_dirs
        for episode in _read_json(directory / "summary.json")["episodes"]
    ]
    total_profit = sum(episode["net_profit"] for episode in episodes)
    weighted_tokens = sum(episode["weighted_tokens"] for episode in episodes)

    return {
        **_trace_metrics(run_dirs),
        "total_profit": total_profit,
        "weighted_tokens": weighted_tokens,
        "profit_per_1000_weighted_tokens": 1000 * total_profit / weighted_tokens if weighted_tokens else None,
        "pass_k": {key: value for key, value in pass_k.items() if key != "per_scenario"} if pass_k else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Каталог артефактов агента, например v0 или v1")
    args = parser.parse_args()
    try:
        report = analyze_traces(args.run_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
