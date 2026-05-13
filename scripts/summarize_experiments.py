"""Сделать из JSON с результатами экспериментов сравнительную таблицу в markdown."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default="reports/phase4/experiments_phase4.json")
    p.add_argument("--out", default="reports/phase4/experiments_phase4.md")
    args = p.parse_args()

    src = ROOT / args.inp
    payload = json.loads(src.read_text(encoding="utf-8"))

    lines: list[str] = []
    lines.append("# Ablation experiments")
    lines.append("")
    w = payload["window"]
    lines.append(f"- Window: `{w['start']}` .. `{w['end']}`")
    lines.append(f"- Rows: **{payload['n_rows']}**, dates: **{payload['n_dates']}**")
    lines.append(f"- Generated: {payload.get('generated', '?')}")
    lines.append("")
    lines.append("| name | skill | CI95 | calendar | shock | quiet | secs | notes |")
    lines.append("| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |")
    for e in payload["experiments"]:
        if "error" in e:
            lines.append(f"| {e['name']} | - | - | - | - | - | - | ERROR: {e['error']} |")
            continue
        ci = f"[{e['skill_ci_low_pct']:+.2f}, {e['skill_ci_high_pct']:+.2f}]"
        lines.append(
            f"| {e['name']} | {e['skill_pct']:+.2f}% | {ci} | {e['calendar_rate_pct']:.2f}% "
            f"| {e['shock_skill_pct']:+.2f}% (n={e['shock_n_dates']}) "
            f"| {e['quiet_skill_pct']:+.2f}% (n={e['quiet_n_dates']}) "
            f"| {e['elapsed_sec']:.0f} | {e['note']} |"
        )
        if "isotonic" in e:
            iso = e["isotonic"]
            ci_iso = f"[{iso['skill_ci_low_pct']:+.2f}, {iso['skill_ci_high_pct']:+.2f}]"
            lines.append(
                f"| {e['name']}_iso | {iso['skill_pct']:+.2f}% | {ci_iso} | {iso['calendar_rate_pct']:.2f}% "
                f"| {iso['shock_skill_pct']:+.2f}% (n={iso['shock_n_dates']}) "
                f"| {iso['quiet_skill_pct']:+.2f}% (n={iso['quiet_n_dates']}) "
                f"| - | post-process: isotonic τ-monotone projection |"
            )

    lines.append("")
    lines.append("## Per-bucket skill (gamma <30d vs vega ≥30d)")
    lines.append("")
    lines.append("| name | gamma n | gamma skill | vega n | vega skill |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for e in payload["experiments"]:
        if "error" in e:
            continue
        pb = e.get("per_bucket", {})
        s = pb.get("short_lt30", {})
        l = pb.get("long_ge30", {})
        s_skill = f"{s.get('skill_pct', float('nan')):+.2f}%" if s.get("n") else "-"
        l_skill = f"{l.get('skill_pct', float('nan')):+.2f}%" if l.get("n") else "-"
        lines.append(f"| {e['name']} | {s.get('n', 0)} | {s_skill} | {l.get('n', 0)} | {l_skill} |")

    out = ROOT / args.out
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
