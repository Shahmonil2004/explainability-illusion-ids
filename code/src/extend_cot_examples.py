"""
extend_cot_examples.py
=======================
Extends logs/agent_cot_examples.json from 8 to 24 real examples (indices
8-23), using the exact same generation call as agent_experiment.py's
generate_cot_examples() -- same prompt template, same distilgpt2 model,
same parameters. The original 8 (indices 0-7, already quoted verbatim in
the manuscript) are left untouched, only appended to.
"""
import sys
import json
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from agent_experiment import MultiAgentIDS  # noqa: E402

REPO_ROOT = Path(__file__).parent.parent
DATA_DIR = REPO_ROOT / 'data'
COT_PATH = REPO_ROOT / 'logs' / 'agent_cot_examples.json'

TARGET_TOTAL = 24  # >= 20+ requested


def main():
    existing = json.loads(COT_PATH.read_text())
    existing_indices = {e['index'] for e in existing}
    print(f"Existing: {len(existing)} examples, indices {sorted(existing_indices)}")

    zero_day_df = pd.read_csv(DATA_DIR / 'zero_day_test.csv')
    agent = MultiAgentIDS()

    from transformers import pipeline
    generator = pipeline("text-generation", model="distilgpt2")

    new_examples = []
    i = 0
    while len(existing) + len(new_examples) < TARGET_TOTAL and i < len(zero_day_df):
        if i in existing_indices:
            i += 1
            continue
        row = zero_day_df.iloc[i]
        text = agent.perception_agent(row)
        prompt = (f"Network flow observation: {text}\n"
                  f"Step-by-step security analysis:")
        t0 = time.perf_counter()
        gen = generator(prompt, max_new_tokens=60, num_return_sequences=1,
                         pad_token_id=50256)
        latency_ms = (time.perf_counter() - t0) * 1000
        rec = {
            'index': int(i),
            'true_label': row['label'],
            'protocol_type': row['protocol_type'],
            'perception_text': text,
            'generated_reasoning': gen[0]['generated_text'][len(prompt):].strip(),
            'latency_ms': latency_ms,
        }
        new_examples.append(rec)
        print(f"[{len(existing) + len(new_examples)}/{TARGET_TOTAL}] "
              f"index={i} label={row['label']} protocol={row['protocol_type']}")
        i += 1

    # Back-fill protocol_type onto the original 8 too, for a consistent schema
    # in the downstream analysis table (derived from the real dataframe, not guessed).
    for e in existing:
        if 'protocol_type' not in e:
            e['protocol_type'] = zero_day_df.iloc[e['index']]['protocol_type']

    combined = existing + new_examples
    COT_PATH.write_text(json.dumps(combined, indent=2))
    print(f"\nSaved {len(combined)} total examples: {COT_PATH.resolve()}")


if __name__ == '__main__':
    main()
