"""Run resumable qwen2.5 scoring on a fixed stratified D_M sample."""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).parent))
from agent_experiment import MultiAgentIDS  # noqa: E402
from data_prep import COL_NAMES  # noqa: E402

REPO_ROOT = Path(__file__).parent.parent
DATA_DIR = REPO_ROOT / "data"
LOGS_DIR = REPO_ROOT / "logs"
RESULTS_DIR = REPO_ROOT / "results"
ZERO_DAY_PATH = DATA_DIR / "zero_day_test.csv"
KDD_TEST_PATH = DATA_DIR / "KDDTest+.txt"
SAMPLE_PATH = RESULTS_DIR / "llm_strong_sample_indices.json"
RAW_PATH = RESULTS_DIR / "llm_strong_raw.jsonl"
PARSE_FAILURES_PATH = LOGS_DIR / "llm_strong_parse_failures.jsonl"
PROGRESS_PATH = LOGS_DIR / "paper2_strong_progress.txt"
MODEL = "qwen2.5:7b"
SAMPLE_SIZE = 1000
SEED = 42

SCORE_PATTERN = re.compile(
    r"(?im)^\s*Malicious probability:\s*(100|[1-9]?\d)\s*$"
)
REASON_PATTERN = re.compile(r"(?im)^\s*Reason:\s*(\S.*?)(?:\r?\n|$)")


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def load_flow_sources():
    """Load D_Z from its validated local file and D_N from the local test copy."""
    for path in (ZERO_DAY_PATH, KDD_TEST_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required local dataset copy not found: {path}")

    zero_day = pd.read_csv(ZERO_DAY_PATH)
    zero_day["label"] = zero_day["label"].astype(str).str.strip()

    test = pd.read_csv(KDD_TEST_PATH, names=COL_NAMES, header=None)
    test = test.drop(columns=["difficulty"], errors="ignore")
    test["label"] = test["label"].astype(str).str.strip()
    normal = test.loc[test["label"] == "normal"].reset_index(drop=True)

    if len(zero_day) != 3750 or len(normal) != 9711:
        raise RuntimeError(
            "Local data no longer matches the previously validated D_M "
            f"components: zero_day={len(zero_day)}, normal={len(normal)}"
        )
    return zero_day.reset_index(drop=True), normal


def make_sample():
    zero_day, normal = load_flow_sources()
    labels = np.concatenate(
        [np.ones(len(zero_day), dtype=np.int8), np.zeros(len(normal), dtype=np.int8)]
    )
    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=SAMPLE_SIZE, random_state=SEED
    )
    _, selected_indices = next(
        splitter.split(np.zeros(len(labels), dtype=np.int8), labels)
    )

    records = []
    for global_index in selected_indices:
        is_zero_day = global_index < len(zero_day)
        source_index = int(global_index if is_zero_day else global_index - len(zero_day))
        y_true = int(is_zero_day)
        records.append(
            {
                "flow_id": f"D_M:{int(global_index)}",
                "d_m_index": int(global_index),
                "source": "zero_day" if is_zero_day else "normal",
                "source_index": source_index,
                "y_true": y_true,
                "label": str(
                    zero_day.iloc[source_index]["label"]
                    if is_zero_day
                    else normal.iloc[source_index]["label"]
                ),
            }
        )

    positive_count = sum(record["y_true"] for record in records)
    negative_count = len(records) - positive_count
    if len(records) != SAMPLE_SIZE or (positive_count, negative_count) != (279, 721):
        raise RuntimeError(
            "Unexpected stratified sample class counts: "
            f"zero_day={positive_count}, normal={negative_count}"
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path = SAMPLE_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(
            {
                "seed": SEED,
                "sample_size": SAMPLE_SIZE,
                "d_m_counts": {"zero_day": 3750, "normal": 9711},
                "sample_counts": {
                    "zero_day": positive_count,
                    "normal": negative_count,
                },
                "flows": records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(temporary_path, SAMPLE_PATH)
    print(
        f"[{timestamp()}] Saved fixed-seed sample: "
        f"{positive_count} zero-day, {negative_count} normal ({SAMPLE_PATH})",
        flush=True,
    )
    return records


def load_sample():
    if SAMPLE_PATH.exists():
        payload = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
        records = payload["flows"]
        if (
            payload.get("seed") != SEED
            or payload.get("sample_size") != SAMPLE_SIZE
            or len(records) != SAMPLE_SIZE
            or len({record["flow_id"] for record in records}) != SAMPLE_SIZE
        ):
            raise RuntimeError(f"Existing sample file is invalid: {SAMPLE_PATH}")
        return records
    return make_sample()


def load_flow_rows():
    zero_day, normal = load_flow_sources()
    sample = load_sample()
    rows = []
    for record in sample:
        frame = zero_day if record["source"] == "zero_day" else normal
        row = frame.iloc[record["source_index"]]
        if int(record["y_true"]) != int(record["source"] == "zero_day"):
            raise RuntimeError(f"Sample label/source mismatch for {record['flow_id']}")
        rows.append((record, row))
    return rows


def read_completed():
    completed = set()
    if not RAW_PATH.exists():
        return completed
    with RAW_PATH.open("r", encoding="utf-8") as raw_file:
        for line_number, line in enumerate(raw_file, start=1):
            try:
                record = json.loads(line)
                flow_id = record["flow_id"]
            except (json.JSONDecodeError, KeyError) as error:
                raise RuntimeError(
                    f"Malformed raw output at {RAW_PATH}:{line_number}: {error}"
                ) from error
            if flow_id in completed:
                raise RuntimeError(f"Duplicate saved flow_id in raw output: {flow_id}")
            completed.add(flow_id)
    return completed


def call_ollama(prompt):
    body = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "seed": SEED, "num_predict": 192},
        "keep_alive": "30m",
    }
    request = Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=600) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Ollama request failed: {error}") from error

    raw_text = payload.get("response")
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise RuntimeError(f"Ollama returned no non-empty response: {payload!r}")
    return raw_text


def build_prompt(perception_text):
    return (
        "You are a network intrusion detection analyst. Estimate the probability "
        "that this flow is a malicious network intrusion rather than normal network "
        "traffic. The two class labels are exactly 'normal network traffic' and "
        "'malicious network intrusion'. Use only the supplied flow facts.\n\n"
        f"Flow: {perception_text}\n\n"
        "Return exactly two lines. The first line must be an integer score from 0 "
        "to 100 in this exact format: Malicious probability: <integer>\n"
        "The second line must be one sentence in this exact format: "
        "Reason: <one sentence>"
    )


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, ensure_ascii=False) + "\n")
        output.flush()
        os.fsync(output.fileno())


def append_progress(completed_count, sample_size, latencies, event="progress"):
    PROGRESS_PATH.parent.mkdir(parents=True, exist_ok=True)
    average_latency = float(np.mean(latencies)) if latencies else 0.0
    with PROGRESS_PATH.open("a", encoding="utf-8") as progress_file:
        progress_file.write(
            f"{timestamp()} event={event} completed={completed_count}/{sample_size} "
            f"mean_latency_sec={average_latency:.3f}\n"
        )
        progress_file.flush()
        os.fsync(progress_file.fileno())


def run(limit=None):
    rows = load_flow_rows()
    completed = read_completed()
    targets = rows if limit is None else rows[:limit]
    pending = [(record, row) for record, row in targets if record["flow_id"] not in completed]
    print(
        f"[{timestamp()}] Model={MODEL}; sample={len(rows)}; "
        f"already_saved={len(completed)}; pending_this_run={len(pending)}",
        flush=True,
    )
    if not pending:
        return

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    latencies = []
    count_before = len(completed)
    perception_agent = object.__new__(MultiAgentIDS)

    with RAW_PATH.open("a", encoding="utf-8") as raw_file:
        for record, row in pending:
            perception_text = perception_agent.perception_agent(row)
            prompt = build_prompt(perception_text)
            started = time.perf_counter()
            raw_text = call_ollama(prompt)
            latency_sec = time.perf_counter() - started

            match = SCORE_PATTERN.search(raw_text)
            parsed_score = int(match.group(1)) if match else None
            reason_match = REASON_PATTERN.search(raw_text)
            rationale = reason_match.group(1).strip() if reason_match else ""
            output_record = {
                **record,
                "raw_text": raw_text,
                "parsed_score": parsed_score,
                "parse_ok": parsed_score is not None,
                "latency_sec": latency_sec,
                "rationale": rationale,
            }
            raw_file.write(json.dumps(output_record, ensure_ascii=False) + "\n")
            raw_file.flush()
            os.fsync(raw_file.fileno())
            completed.add(record["flow_id"])
            latencies.append(latency_sec)

            if parsed_score is None:
                append_jsonl(
                    PARSE_FAILURES_PATH,
                    {
                        "timestamp": timestamp(),
                        "flow_id": record["flow_id"],
                        "raw_text": raw_text,
                        "reason": "No standalone integer score line matched strict regex",
                    },
                )
                print(
                    f"[{timestamp()}] PARSE_FAILURE flow_id={record['flow_id']}",
                    flush=True,
                )

            completed_total = len(completed)
            if completed_total % 50 == 0:
                append_progress(completed_total, SAMPLE_SIZE, latencies)
                print(
                    f"[{timestamp()}] Progress {completed_total}/{SAMPLE_SIZE}; "
                    f"last_latency_sec={latency_sec:.3f}; "
                    f"parse_ok={output_record['parse_ok']}",
                    flush=True,
                )

    if len(completed) == SAMPLE_SIZE:
        append_progress(
            len(completed),
            SAMPLE_SIZE,
            latencies,
            event="all_flows_complete",
        )
    elif len(completed) == count_before + len(pending):
        print(
            f"[{timestamp()}] This invocation completed {len(pending)} flows; "
            f"total_saved={len(completed)}/{SAMPLE_SIZE}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="Process only the first N sample rows")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    run(args.limit)


if __name__ == "__main__":
    main()
