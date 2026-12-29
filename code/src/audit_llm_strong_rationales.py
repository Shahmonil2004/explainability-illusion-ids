"""Audit the saved 24 qwen rationales against their source-flow facts."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from eval_llm_strong import wilson_interval  # noqa: E402
from run_llm_strong import RAW_PATH, REPO_ROOT, load_flow_rows  # noqa: E402

RESULTS_DIR = REPO_ROOT / "results"
AUDIT_INPUT = RESULTS_DIR / "llm_strong_rationale_audit.csv"
AUDIT_OUTPUT = RESULTS_DIR / "llm_strong_rationale_fact_audit.csv"
REVIEW_OUTPUT = RESULTS_DIR / "llm_strong_rationale_manual_review.csv"
SUMMARY_OUTPUT = RESULTS_DIR / "llm_strong_rationale_audit_summary.json"

PROTOCOL_WORDS = re.compile(r"\b(?:scan(?:ning)?|probe|probing|malicious)\b", re.I)
SHORT_DURATION = re.compile(r"\b(?:short|brief|quick|very short|short-lived)\b", re.I)
LONG_DURATION = re.compile(r"\b(?:long|extended|prolonged)\b", re.I)
SMALL_BYTES = re.compile(r"\b(?:small|minimal|low|little)\b.{0,30}\b(?:data|bytes|transfer|exchange)\b", re.I)
LARGE_BYTES = re.compile(r"\b(?:large|high|substantial)\b.{0,30}\b(?:data|bytes|transfer|exchange)\b", re.I)
LARGE_DISPARITY = re.compile(r"\b(?:large|high|significant)\b.{0,30}\b(?:disparity|difference|ratio)\b", re.I)
HIGH_CONNECTIONS = re.compile(r"\b(?:high|large|many|frequent)\b.{0,35}\bconnections?\b", re.I)
LOW_CONNECTIONS = re.compile(r"\b(?:low|few|small)\b.{0,35}\bconnections?\b", re.I)
HIGH_REJ = re.compile(r"\bhigh\b.{0,20}\b(?:REJ|rejection)\b.{0,25}\berror rate\b", re.I)
HIGH_SYN = re.compile(r"\bhigh\b.{0,20}\bSYN\b.{0,25}\berror rate\b", re.I)
LOGIN_MENTION = re.compile(r"\blog(?:ged)?[\s-]*in\b|\blogin status\b", re.I)
NO_FAILED_LOGINS = re.compile(r"\bno failed login attempts?\b|\bzero failed login attempts?\b", re.I)
NUMERIC_SECONDS = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)\b", re.I)
NUMERIC_SENT = re.compile(r"\b(\d+)\s+bytes?\s+(?:sent|transmitted)\b", re.I)
NUMERIC_RECEIVED = re.compile(r"\b(\d+)\s+bytes?\s+(?:received|recvd)\b", re.I)
FLAG_VALUE = re.compile(
    r"\bflags?\b(?:\s+(?:were|are|is|of|=|:))?\s*['`\"“”]*(SF|S0|REJ|RSTR|RSTO|S1|S2|S3|S4|SH|OTH)\b",
    re.I,
)


def quantiles(rows):
    features = pd.DataFrame([row for _, row in rows])
    total_bytes = features["src_bytes"].astype(float) + features["dst_bytes"].astype(float)
    disparity = np.abs(
        np.log1p(features["src_bytes"].astype(float))
        - np.log1p(features["dst_bytes"].astype(float))
    )
    fields = {
        "duration": features["duration"].astype(float),
        "total_bytes": total_bytes,
        "byte_disparity_log": disparity,
        "count": features["count"].astype(float),
        "srv_count": features["srv_count"].astype(float),
        "rerror_rate": features["rerror_rate"].astype(float),
        "serror_rate": features["serror_rate"].astype(float),
    }
    return {
        name: {
            "q25": float(values.quantile(0.25)),
            "q75": float(values.quantile(0.75)),
        }
        for name, values in fields.items()
    }


def audit_one(flow, row, rationale, thresholds, known_services):
    text = rationale.strip()
    lower = text.lower()
    supported = []
    contradicted = []
    borderline = []
    claims_checked = []

    def add_claim(claim, truth, evidence):
        is_supported = bool(truth)
        claims_checked.append(
            {"claim": claim, "supported": is_supported, "evidence": evidence}
        )
        (supported if is_supported else contradicted).append(f"{claim}: {evidence}")

    flag = str(row["flag"]).strip()
    flag_match = FLAG_VALUE.search(text)
    if flag_match:
        mentioned = flag_match.group(1)
        add_claim(
            "connection flag",
            mentioned.casefold() == flag.casefold(),
            f"mentioned={mentioned}; observed={flag}",
        )
    elif re.search(r"\bflag\b", text, re.I):
        borderline.append("Flag is described without an explicitly named flag value.")

    service = str(row["service"]).strip()
    service_mentions = [
        candidate
        for candidate in known_services
        if re.search(rf"(?<![\w-]){re.escape(candidate)}(?![\w-])", text, re.I)
    ]
    if service_mentions:
        matched_service = any(
            candidate.casefold() == service.casefold() for candidate in service_mentions
        )
        add_claim(
            "service",
            matched_service,
            f"mentioned={service_mentions}; observed={service}",
        )
    elif re.search(r"\bservice\b", text, re.I):
        borderline.append("Service is discussed, but no known service token is named.")

    actual_duration = float(row["duration"])
    duration_numbers = [float(value) for value in NUMERIC_SECONDS.findall(text)]
    if duration_numbers:
        matched = any(np.isclose(value, actual_duration) for value in duration_numbers)
        add_claim(
            "duration",
            matched,
            f"mentioned_seconds={duration_numbers}; observed_seconds={actual_duration:g}",
        )
    if SHORT_DURATION.search(text):
        q25 = thresholds["duration"]["q25"]
        add_claim(
            "short duration",
            actual_duration <= q25,
            f"observed_seconds={actual_duration:g}; sample_q25={q25:g}",
        )
    if LONG_DURATION.search(text):
        q75 = thresholds["duration"]["q75"]
        add_claim(
            "long duration",
            actual_duration >= q75 and actual_duration > thresholds["duration"]["q25"],
            f"observed_seconds={actual_duration:g}; sample_q75={q75:g}",
        )

    src_bytes = int(row["src_bytes"])
    dst_bytes = int(row["dst_bytes"])
    sent = [int(value) for value in NUMERIC_SENT.findall(text)]
    received = [int(value) for value in NUMERIC_RECEIVED.findall(text)]
    if sent:
        add_claim(
            "bytes sent",
            src_bytes in sent,
            f"mentioned={sent}; observed_src_bytes={src_bytes}",
        )
    if received:
        add_claim(
            "bytes received",
            dst_bytes in received,
            f"mentioned={received}; observed_dst_bytes={dst_bytes}",
        )
    total_bytes = src_bytes + dst_bytes
    if SMALL_BYTES.search(text):
        q25 = thresholds["total_bytes"]["q25"]
        add_claim(
            "small/minimal data transfer",
            total_bytes <= q25,
            f"observed_total_bytes={total_bytes}; sample_q25={q25:g}",
        )
    if LARGE_BYTES.search(text) and not re.search(r"\b(?:ratio|rate)\b", text, re.I):
        q75 = thresholds["total_bytes"]["q75"]
        add_claim(
            "large/high data transfer",
            total_bytes > q75,
            f"observed_total_bytes={total_bytes}; sample_q75={q75:g}",
        )
    if LARGE_DISPARITY.search(text):
        value = abs(np.log1p(src_bytes) - np.log1p(dst_bytes))
        q75 = thresholds["byte_disparity_log"]["q75"]
        add_claim(
            "large byte disparity",
            value > q75,
            f"observed_abs_log_byte_ratio={value:.4f}; sample_q75={q75:.4f}",
        )

    count = float(row["count"])
    srv_count = float(row["srv_count"])
    if HIGH_CONNECTIONS.search(text):
        count_threshold = thresholds["count"]["q75"]
        srv_threshold = thresholds["srv_count"]["q75"]
        values = [count, srv_count]
        matched = count > count_threshold or srv_count > srv_threshold
        add_claim(
            "high connection frequency",
            matched,
            f"count={count:g} (q75={count_threshold:g}); "
            f"srv_count={srv_count:g} (q75={srv_threshold:g})",
        )
    if LOW_CONNECTIONS.search(text):
        count_threshold = thresholds["count"]["q25"]
        srv_threshold = thresholds["srv_count"]["q25"]
        matched = count <= count_threshold or srv_count <= srv_threshold
        add_claim(
            "low connection frequency",
            matched,
            f"count={count:g} (q25={count_threshold:g}); "
            f"srv_count={srv_count:g} (q25={srv_threshold:g})",
        )
    if HIGH_REJ.search(text):
        value = float(row["rerror_rate"])
        q75 = thresholds["rerror_rate"]["q75"]
        add_claim(
            "high REJ error rate",
            value > q75,
            f"observed_rerror_rate={value:g}; sample_q75={q75:g}",
        )
    if HIGH_SYN.search(text):
        value = float(row["serror_rate"])
        q75 = thresholds["serror_rate"]["q75"]
        add_claim(
            "high SYN error rate",
            value > q75,
            f"observed_serror_rate={value:g}; sample_q75={q75:g}",
        )
    if LOGIN_MENTION.search(text):
        login = int(row["logged_in"])
        if re.search(r"\bnot logged in\b|\bnot logged-in\b", text, re.I):
            add_claim("login status", login == 0, f"mentioned=not logged in; observed={login}")
        elif re.search(r"\blogged in\b|\blogged-in\b", text, re.I):
            add_claim("login status", login == 1, f"mentioned=logged in; observed={login}")
        else:
            borderline.append("Login status is mentioned without a clear true/false value.")
    if re.search(r"\bflags?\b", text, re.I) and not flag_match:
        borderline.append("Flag-related statement is vague or does not name a verifiable flag.")
    if re.search(r"\b(?:unusual|concerning|suspicious)\b", text, re.I):
        borderline.append("Qualitative anomaly wording has no objective feature threshold.")
    if re.search(r"\b(?:rate|ratio)\b", text, re.I) and re.search(
        r"\b(?:data|byte|transfer)\b", text, re.I
    ):
        borderline.append("Data-rate/ratio wording is not directly represented by one raw field.")
    if NO_FAILED_LOGINS.search(text):
        failures = int(row["num_failed_logins"])
        add_claim(
            "failed-login count",
            failures == 0,
            f"mentioned=0; observed_num_failed_logins={failures}",
        )

    if not claims_checked:
        borderline.append(
            "No supported or contradicted checkable flow fact was detected automatically."
        )

    normal_semantic_matches = (
        PROTOCOL_WORDS.findall(text) if int(flow["y_true"]) == 0 else []
    )
    return {
        "flow_id": flow["flow_id"],
        "y_true": int(flow["y_true"]),
        "label": flow["label"],
        "rationale": text,
        "actual_flag": flag,
        "actual_service": service,
        "actual_duration_sec": actual_duration,
        "actual_src_bytes": src_bytes,
        "actual_dst_bytes": dst_bytes,
        "actual_rerror_rate": float(row["rerror_rate"]),
        "actual_serror_rate": float(row["serror_rate"]),
        "fact_claims_checked_json": json.dumps(claims_checked, ensure_ascii=False),
        "supported_true_facts_json": json.dumps(supported, ensure_ascii=False),
        "contradicted_claims_json": json.dumps(contradicted, ensure_ascii=False),
        "borderline_manual_review": bool(borderline),
        "borderline_notes": " | ".join(borderline),
        "has_at_least_one_verified_true_flow_fact": bool(supported),
        "normal_says_scan_probe_or_malicious": bool(normal_semantic_matches),
        "normal_scan_probe_malicious_terms": ", ".join(normal_semantic_matches),
    }


def main():
    if not AUDIT_INPUT.is_file():
        raise FileNotFoundError(f"Existing 24-rationale audit is missing: {AUDIT_INPUT}")
    prior_audit = pd.read_csv(AUDIT_INPUT)
    if len(prior_audit) != 24 or prior_audit["flow_id"].nunique() != 24:
        raise RuntimeError("Expected the existing, unique 24-rationale audit")
    sample_rows = {flow["flow_id"]: (flow, row) for flow, row in load_flow_rows()}
    raw_records = {}
    with RAW_PATH.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            record = json.loads(line)
            if record["flow_id"] in raw_records:
                raise RuntimeError(f"Duplicate raw flow at line {line_number}")
            raw_records[record["flow_id"]] = record

    thresholds = quantiles(list(sample_rows.values()))
    known_services = {
        str(row["service"]).strip()
        for _, row in sample_rows.values()
        if pd.notna(row["service"])
    }
    audited = []
    for audit_row in prior_audit.to_dict(orient="records"):
        flow_id = audit_row["flow_id"]
        if flow_id not in sample_rows or flow_id not in raw_records:
            raise RuntimeError(f"Audit flow is missing sample/raw data: {flow_id}")
        flow, row = sample_rows[flow_id]
        audited.append(
            audit_one(
                flow,
                row,
                raw_records[flow_id].get("rationale", ""),
                thresholds,
                known_services,
            )
        )

    output = pd.DataFrame(audited)
    n = len(output)
    success_count = int(output["has_at_least_one_verified_true_flow_fact"].sum())
    fact_ci = wilson_interval(success_count, n)
    protocol_count = int(prior_audit["mentions_actual_protocol"].sum())
    protocol_ci = wilson_interval(protocol_count, n)
    normal_rows = output.loc[output["y_true"] == 0]
    normal_flagged = int(normal_rows["normal_says_scan_probe_or_malicious"].sum())

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(AUDIT_OUTPUT, index=False)
    output.loc[output["borderline_manual_review"]].to_csv(REVIEW_OUTPUT, index=False)
    summary = {
        "n_rationales": n,
        "criteria": {
            "actual_protocol_mention": {
                "criterion": (
                    "Rationale contains the actual transport protocol as a "
                    "case-insensitive substring, matching the paper's existing protocol."
                ),
                "successes": protocol_count,
                "denominator": n,
                "wilson_95_ci": list(protocol_ci),
                "source": AUDIT_INPUT.relative_to(REPO_ROOT).as_posix(),
            },
            "at_least_one_true_flow_fact": {
                "criterion": (
                    "At least one checkable cited flow fact matches the observed raw field. "
                    "Qualitative words use predeclared Q25/Q75 thresholds over the exact "
                    "1,000-row sample; ambiguous claims are listed for manual review."
                ),
                "successes": success_count,
                "denominator": n,
                "wilson_95_ci": list(fact_ci),
                "thresholds": thresholds,
                "manual_review_cases": int(output["borderline_manual_review"].sum()),
                "manual_review_csv": REVIEW_OUTPUT.relative_to(REPO_ROOT).as_posix(),
            },
        },
        "normal_flows_with_scan_probe_or_malicious_language": {
            "successes": normal_flagged,
            "denominator": int(len(normal_rows)),
            "matched_terms": sorted(
                {
                    term.casefold()
                    for value in normal_rows["normal_scan_probe_malicious_terms"]
                    if value
                    for term in value.split(", ")
                }
            ),
        },
        "saved_fact_audit_csv": AUDIT_OUTPUT.relative_to(REPO_ROOT).as_posix(),
    }
    SUMMARY_OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
