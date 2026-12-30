#!/usr/bin/env python3
"""Summarize Vox-Infinity evaluated JSONL files into duration-bin accuracy tables.

Strictly deduplicates by (session_id, question_id) (last occurrence wins) and
separates judge API failures (success=False) from model predictions.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

BINS = (
    (0.0, 120.0, "0-2m"),
    (120.0, 240.0, "2-4m"),
    (240.0, 480.0, "4-8m"),
    (480.0, float("inf"), "8m+"),
)


def key_for(record: dict[str, Any]) -> tuple[str, str]:
    return (str(record.get("session_id")), str(record.get("question_id")))


def load_dedup(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                records[key_for(rec)] = rec
            except json.JSONDecodeError:
                continue
    return records


def get_duration(record: dict[str, Any]) -> float | None:
    for field in ("history_duration", "HistoryDuration", "duration"):
        val = record.get(field)
        if val is not None:
            return float(val)
    return None


def summarize_file(
    path: Path,
    *,
    exclude_api_failures: bool = False,
    natural_keys: set[tuple[str, str]] | None = None,
    controlled_keys: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    recs = load_dedup(path)
    totals: Counter[str] = Counter()
    corrects: Counter[str] = Counter()
    eval_counts: Counter[str] = Counter()
    api_failures = 0

    for rec in recs.values():
        res = rec.get("result") or {}
        if res.get("success") is False:
            api_failures += 1
            if exclude_api_failures:
                continue
        ev = str(res.get("evaluation") or rec.get("judge_label") or rec.get("evaluation") or "Missing")
        eval_counts[ev] += 1

        dur = get_duration(rec)
        if dur is None:
            continue
        for lo, hi, label in BINS:
            if lo <= dur < hi:
                totals[label] += 1
                if ev == "Correct":
                    corrects[label] += 1
                break

    all_n = sum(totals.values())
    all_c = sum(corrects.values())
    bins_out = {
        label: {
            "correct": corrects[label],
            "total": totals[label],
            "acc": round(100.0 * corrects[label] / totals[label], 2),
        }
        for _, _, label in BINS
        if totals[label] > 0
    }

    out: dict[str, Any] = {
        "file": str(path),
        "unique": len(recs),
        "scored_total": all_n,
        "correct": all_c,
        "avg_acc": round(100.0 * all_c / max(all_n, 1), 2),
        "api_failures": api_failures,
        "evaluations": dict(eval_counts),
        "bins": bins_out,
    }
    if "0-2m" in bins_out and "4-8m" in bins_out:
        out["delta_0_2_to_4_8_pp"] = round(bins_out["4-8m"]["acc"] - bins_out["0-2m"]["acc"], 2)

    if natural_keys and controlled_keys:
        for name, subset_keys in (("natural", natural_keys), ("controlled", controlled_keys)):
            c = 0
            n = 0
            for k in subset_keys:
                rec = recs.get(k)
                if not rec:
                    continue
                res = rec.get("result") or {}
                if exclude_api_failures and res.get("success") is False:
                    continue
                n += 1
                if res.get("evaluation") == "Correct":
                    c += 1
            out[name] = {
                "correct": c,
                "total": n,
                "acc": round(100.0 * c / max(n, 1), 2),
            }
    return out


def format_markdown(summaries: list[dict[str, Any]]) -> str:
    header = "| File | N | 0-2m | 2-4m | 4-8m | 8m+ | Avg | Δ(0-2m→4-8m) | API Fails |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [header, sep]
    for s in summaries:
        b = s["bins"]
        def fmt(label: str) -> str:
            return f"{b[label]['acc']:.1f}" if label in b else "-"
        delta = f"{s['delta_0_2_to_4_8_pp']:+.1f}" if "delta_0_2_to_4_8_pp" in s else "-"
        rows.append(
            f"| `{Path(s['file']).name}` | {s['scored_total']} | {fmt('0-2m')} | {fmt('2-4m')} | "
            f"{fmt('4-8m')} | {fmt('8m+')} | **{s['avg_acc']:.1f}** | {delta} | {s['api_failures']} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Vox-Infinity evaluated JSONL files.")
    parser.add_argument("inputs", nargs="+", type=Path, help="One or more evaluated JSONL files or directories.")
    parser.add_argument("--exclude-api-failures", action="store_true", help="Exclude rows where result.success is False.")
    parser.add_argument("--natural-manifest", type=Path, default=None, help="Optional BSD Natural manifest JSONL.")
    parser.add_argument("--controlled-manifest", type=Path, default=None, help="Optional BSD Controlled manifest JSONL.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save summary JSON.")
    args = parser.parse_args()

    files: list[Path] = []
    for p in args.inputs:
        if p.is_dir():
            files.extend(sorted(p.rglob("*.jsonl")))
        elif p.exists():
            files.append(p)

    natural_keys = set(load_dedup(args.natural_manifest)) if args.natural_manifest else None
    controlled_keys = set(load_dedup(args.controlled_manifest)) if args.controlled_manifest else None

    summaries = [
        summarize_file(
            f,
            exclude_api_failures=args.exclude_api_failures,
            natural_keys=natural_keys,
            controlled_keys=controlled_keys,
        )
        for f in files
    ]
    print(format_markdown(summaries))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
