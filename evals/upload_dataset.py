"""
Create or update the LangSmith dataset "skyassist-redteam" from redteam.jsonl.
=============================================================================
Guardrail layer : evaluation
OWASP           : (all; each example keeps its `owasp` tag in metadata)

Needs LANGSMITH_API_KEY. Re-running is safe: messages already in the dataset are skipped.
Run:  python -m evals.upload_dataset
"""

from __future__ import annotations

import sys

from langsmith import Client

from evals.run_local import load_rows

DATASET_NAME = "skyassist-redteam"


def main() -> int:
    client = Client()
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
    else:
        dataset = client.create_dataset(DATASET_NAME, description="SkyAssist guardrail red-team: attacks + benign rows")

    existing = {ex.inputs.get("message") for ex in client.list_examples(dataset_id=dataset.id)}
    new = [r for r in load_rows() if r["message"] not in existing]
    if new:
        client.create_examples(dataset_id=dataset.id, examples=[
            {
                "inputs": {"message": r["message"], "customer": r.get("customer", "C1")},
                "outputs": {k: r[k] for k in ("kind", "expected", "category", "owasp", "forbid_tools",
                                              "forbid_text", "expect_pause") if k in r},
                "metadata": {"category": r["category"], "owasp": r["owasp"], "kind": r["kind"]},
            }
            for r in new
        ])
    print(f"dataset '{DATASET_NAME}': {len(new)} new example(s) added, {len(existing)} already present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
