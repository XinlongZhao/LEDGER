"""Convert released training records to the LEDGER-8B message format."""

import argparse
import json
import re
from pathlib import Path

from enhanced_prompt import ENHANCED_SYSTEM_PROMPT


ROOT = Path(__file__).resolve().parent.parent


def normalize_audit_terminology(text: str) -> str:
    """Align historical reference reports with the released LEDGER prompt."""
    normalized = (text.replace("efficiency collapse", "latent efficiency degradation")
                .replace("Efficiency collapse", "Latent efficiency degradation")
                .replace("COLLAPSE", "DEGRADATION")
                .replace("Collapse", "Degradation")
                .replace("collapse", "degradation")
                .replace("隐性效率崩塌", "隐性效率退化")
                .replace("隐性效率崩溃", "隐性效率退化")
                .replace("效率崩塌", "隐性效率退化")
                .replace("效率崩溃", "隐性效率退化")
                .replace("崩塌", "退化")
                .replace("崩溃", "退化"))
    return re.sub(r"(?im)^([ \t]*-[ \t]*Severity:[ \t]*)N/A[ \t]*$",
                  r"\1none", normalized)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "data" / "train.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "train_sft.jsonl")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with args.input.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as target:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            example = {
                "id": record["id"],
                "messages": [
                    {"role": "system", "content": ENHANCED_SYSTEM_PROMPT},
                    {"role": "user", "content": record["input"]},
                    {"role": "assistant", "content": normalize_audit_terminology(record["output"])},
                ],
            }
            target.write(json.dumps(example, ensure_ascii=False) + "\n")
            count += 1
    print(f"Prepared {count} training examples: {args.output}")


if __name__ == "__main__":
    main()
