"""Просмотр пары сохранённых трасс без сети и изменения файлов."""
import argparse
import json
from pathlib import Path


def show(row):
    print(f"\n{row['mode'].upper()}  {row['scenario_id']}  #{row['run_index']}")
    for step in row["steps"]:
        before, after = step["state_before"], step["state_after"]
        changes = {key: [before.get(key), value] for key, value in after.items()
                   if before.get(key) != value}
        print(f"  {step['step']:2}. Раунд {step['round']} · {step['role']} · "
              f"{step['tool']} {step['args']}")
        print("      Ответ:", step["observation"])
        if changes:
            print("      Изменения [до, после]:", changes)
    for h in row["handoffs"]:
        print(f"  Раунд {h['round_num']} · {h['sender']} → {h['recipient']} · "
              f"{h['kind']}: {h.get('payload') if h['valid'] else h['error']}")
    if row["fallback_triggered"]:
        print("  Передача человеку:", row["fallback_reason"])
    print("  Итог:", row["final_state"]["status"], row["summary"])
    for check in row["invariants"]:
        print("  ", check["name"], "OK" if check["passed"] else check.get("detail", "Ошибка"))
    print(f"  success={row['success']} score={row['score']:.4f} "
          f"вызовов={row['calls']} взвешенных токенов={row['weighted_tokens']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/final"))
    parser.add_argument("scenario")
    parser.add_argument("repeat", type=int, choices=[1, 2])
    args = parser.parse_args()
    pair = []
    for mode in ("single", "multi"):
        path = args.runs / mode / "traces.jsonl"
        try:
            rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
            matches = [r for r in rows if (r["scenario_id"], r["run_index"]) ==
                       (args.scenario, args.repeat)]
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"Ошибка чтения {path}: {exc}")
        if len(matches) != 1:
            parser.error(f"{mode}: найдено эпизодов {len(matches)}. Сценарии: "
                         + ", ".join(sorted({r["scenario_id"] for r in rows})))
        pair.append(matches[0])
    for row in pair:
        show(row)
    print(f"\nРазность баллов Multi − Single: {pair[1]['score'] - pair[0]['score']:+.4f}")


if __name__ == "__main__":
    main()
