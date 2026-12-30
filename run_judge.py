#!/usr/bin/env python3
"""Resumable, dependency-light LLM-as-a-Judge runner for Vox-Infinity.

Users supply their own OpenAI-compatible API endpoint, API key, and judge model
via config.yaml, environment variables, or CLI arguments.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from prompts import build_judge_prompt

VALID_LABELS = {"Correct", "Incorrect", "Unknown"}


def load_yaml_minimal(path: Path) -> dict[str, Any]:
    """Load simple nested YAML using PyYAML if available, else a minimal parser."""
    if not path.exists():
        return {}
    try:
        import yaml  # type: ignore

        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except ImportError:
        result: dict[str, Any] = {}
        section: str | None = None
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            if not line.startswith(" ") and line.endswith(":"):
                section = line[:-1].strip()
                result[section] = {}
            elif ":" in line:
                k, v = line.split(":", 1)
                val: Any = v.strip().strip('"').strip("'")
                if val.lower() == "true":
                    val = True
                elif val.lower() == "false":
                    val = False
                elif val.lower() in ("null", "none", ""):
                    val = "" if val == "" else None
                else:
                    try:
                        val = int(val)
                    except ValueError:
                        try:
                            val = float(val)
                        except ValueError:
                            pass
                if section is not None:
                    result[section][k.strip()] = val
                else:
                    result[k.strip()] = val
        return result


def key_for(record: dict[str, Any]) -> tuple[str, str]:
    return (str(record.get("session_id")), str(record.get("question_id")))


def load_dedup(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    records: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.exists():
        return records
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


def parse_label(text: str) -> tuple[str, str | None]:
    stripped = text.strip()
    lowered = stripped.lower()
    if lowered == "correct" or lowered.startswith("correct"):
        return "Correct", None
    if lowered == "incorrect" or lowered.startswith("incorrect"):
        return "Incorrect", None
    if lowered == "unknown" or lowered.startswith("unknown"):
        return "Unknown", None
    return "Unknown", f"unexpected_label: {stripped[:120]}"


def call_judge(
    *,
    api_url: str,
    api_key: str,
    model: str,
    prompt: str,
    temperature: float,
    timeout_seconds: int,
    max_retries: int,
) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
    ).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err = ""
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(api_url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            label, err = parse_label(content)
            return {
                "evaluation": label,
                "score": 1 if label == "Correct" else 0,
                "success": True,
                "error": err,
                "judge_model": model,
            }
        except urllib.error.HTTPError as e:
            last_err = f"HTTP {e.code}"
            wait = min(60, 3 * (attempt + 1)) if e.code == 429 else min(30, 2**attempt)
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
            time.sleep(min(30, 2**attempt))

    return {
        "evaluation": "Unknown",
        "score": 0,
        "success": False,
        "error": last_err or "max_retries_exceeded",
        "judge_model": model,
    }


def normalize_api_url(api_base: str) -> str:
    base = api_base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Vox-Infinity LLM-as-a-Judge evaluation.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--input", type=Path, default=None, help="Input predictions JSONL.")
    parser.add_argument("--output", type=Path, default=None, help="Output evaluated JSONL.")
    parser.add_argument("--reuse", type=Path, default=None, help="Optional existing evaluated JSONL to reuse.")
    parser.add_argument("--has-options", action="store_true", help="Accepted for compatibility. All tasks use the open-ended prompt.")
    parser.add_argument("--api-base", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml_minimal(args.config)
    jcfg = cfg.get("judge", {})
    ecfg = cfg.get("evaluation", {})

    api_base = args.api_base or os.getenv("VOX_JUDGE_API_BASE") or jcfg.get("api_base") or ""
    api_key = args.api_key or os.getenv("VOX_JUDGE_API_KEY") or jcfg.get("api_key") or ""
    model = args.model or os.getenv("VOX_JUDGE_MODEL") or jcfg.get("model") or ""
    temperature = float(jcfg.get("temperature", 0.0) or 0.0)
    timeout_seconds = int(jcfg.get("timeout_seconds", 60) or 60)
    max_retries = int(jcfg.get("max_retries", 8) or 8)
    workers = int(args.workers or jcfg.get("workers", 8) or 8)

    in_path = args.input or (Path(ecfg["input_jsonl"]) if ecfg.get("input_jsonl") else None)
    out_path = args.output or (Path(ecfg["output_jsonl"]) if ecfg.get("output_jsonl") else None)

    if not api_base or not api_key or not model:
        raise SystemExit(
            "Missing judge configuration. Fill in judge.api_base, judge.api_key, and judge.model "
            "in config.yaml (or pass --api-base / --api-key / --model / VOX_JUDGE_* env vars)."
        )
    if not in_path or not out_path:
        raise SystemExit("Missing --input / --output (or evaluation.input_jsonl / output_jsonl in config.yaml).")

    api_url = normalize_api_url(api_base)
    src = load_dedup(in_path)
    done: dict[tuple[str, str], dict[str, Any]] = {}

    for existing_path in (args.reuse, out_path):
        if existing_path and existing_path.exists():
            for k, rec in load_dedup(existing_path).items():
                res = rec.get("result") or {}
                if res.get("success") is True and res.get("evaluation") in VALID_LABELS:
                    done[k] = rec

    todo = [k for k in src if k not in done]
    print(f"Input={in_path} | unique={len(src)} | reused_ok={len(set(src) & set(done))} | todo={len(todo)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.exists():
        with out_path.open("w", encoding="utf-8") as f:
            for k in src:
                if k in done:
                    f.write(json.dumps(done[k], ensure_ascii=False) + "\n")

    lock = threading.Lock()
    completed = 0
    failed = 0
    t0 = time.time()

    def work(k: tuple[str, str]) -> tuple[tuple[str, str], dict[str, Any]]:
        rec = dict(src[k])
        prompt = build_judge_prompt(
            question=str(rec.get("question", "")),
            correct_answer=str(rec.get("correct_answer", "")),
            model_output=str(rec.get("model_output", "")),
        )
        rec["result"] = call_judge(
            api_url=api_url,
            api_key=api_key,
            model=model,
            prompt=prompt,
            temperature=temperature,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )
        return k, rec

    with out_path.open("a", encoding="utf-8") as f:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(work, k) for k in todo]
            for fut in as_completed(futures):
                k, rec = fut.result()
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    done[k] = rec
                    completed += 1
                    if not rec["result"].get("success"):
                        failed += 1
                    if completed % 100 == 0 or completed == len(todo):
                        elapsed = time.time() - t0
                        rate = completed / max(elapsed, 1e-6)
                        print(f"[{out_path.name}] {completed}/{len(todo)} (fail={failed}) {rate:.2f} req/s")

    print(f"Done. Output written to {out_path} (failed={failed}).")


if __name__ == "__main__":
    main()
