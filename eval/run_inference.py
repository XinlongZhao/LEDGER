"""
LEDGER inference: run a model on the test set and save predictions.

Supports any OpenAI-compatible API endpoint (cloud or local vLLM).
Resume-safe: skips already-predicted IDs on restart.

Usage:
    python run_inference.py --model gpt-5.2
    python run_inference.py --model qwen3-8b-sft --prompt enhanced --api-base BASE_URL
    python run_inference.py --model qwen3-8b --concurrency 10
"""

import argparse
import json
import logging
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import config
from api_client import APIClient
from prompts import PRIMARY_SYSTEM_PROMPT
from extract_labels import extract_from_primary, validate_labels

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
from enhanced_prompt import ENHANCED_SYSTEM_PROMPT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def load_jsonl(path: str) -> list:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def load_existing_ids(path: str) -> set:
    ids = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        ids.add(json.loads(line).get("id", ""))
                    except json.JSONDecodeError:
                        continue
    return ids


def infer_one(client: APIClient, item: dict, model: str, temperature: float,
              max_tokens: int, system_prompt: str, extra_body: dict = None) -> dict:
    user_content = item["input"]

    output = client.call(
        model=model,
        system_prompt=system_prompt,
        user_content=user_content,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=config.TIMEOUT,
        extra_body=extra_body,
    )

    labels = extract_from_primary(output)
    num_steps = len(item.get("gt", {}).get("step_judgments", {}))
    valid = validate_labels(labels, num_steps) if labels else False

    return {
        "id": item["id"],
        "output": output,
        "labels_extracted": labels,
        "extraction_valid": valid,
    }


def main():
    parser = argparse.ArgumentParser(description="LEDGER: run model inference")
    parser.add_argument("--model", required=True, help="Model name to evaluate")
    parser.add_argument("--prompt", choices=["original", "enhanced"], default="original",
                        help="Use the original audit prompt for zero-shot models or the enhanced prompt for LEDGER-8B")
    parser.add_argument("--test-file", default=None, help="Path to test.jsonl")
    parser.add_argument("--output-dir", default=None, help="Override output directory (default: config.RESULTS_DIR)")
    parser.add_argument("--api-base", default=None, help="Override API base URL")
    parser.add_argument("--api-key", default=None, help="Override API key")
    parser.add_argument("--concurrency", type=int, default=config.DEFAULT_CONCURRENCY)
    parser.add_argument("--temperature", type=float, default=config.TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=config.MAX_TOKENS)
    parser.add_argument("--disable-thinking", action="store_true", help="Disable thinking mode for Qwen3 models")
    args = parser.parse_args()

    if args.api_base:
        config.API_BASE_URL = args.api_base
    if args.api_key:
        config.API_KEY = args.api_key

    test_file = args.test_file or config.TEST_FILE
    if not os.path.exists(test_file):
        logger.error("Test file not found: %s", test_file)
        sys.exit(1)

    model_safe = args.model.replace("/", "_").replace(":", "_")
    if args.prompt == "enhanced":
        model_safe += "_enhanced"
    system_prompt = ENHANCED_SYSTEM_PROMPT if args.prompt == "enhanced" else PRIMARY_SYSTEM_PROMPT
    base_results_dir = args.output_dir or config.RESULTS_DIR
    output_dir = os.path.join(base_results_dir, model_safe)
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "predictions.jsonl")

    logger.info("Model: %s", args.model)
    logger.info("Prompt: %s", args.prompt)
    logger.info("Test file: %s", test_file)
    logger.info("Output: %s", output_path)

    data = load_jsonl(test_file)
    logger.info("Loaded %d test records", len(data))

    existing_ids = load_existing_ids(output_path)
    if existing_ids:
        logger.info("Resuming: %d predictions already exist", len(existing_ids))

    items_to_run = [item for item in data if item["id"] not in existing_ids]
    if not items_to_run:
        logger.info("All predictions already exist. Done.")
        return

    logger.info("Running inference on %d items (concurrency=%d)", len(items_to_run), args.concurrency)

    extra_body = None
    if args.disable_thinking:
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
        logger.info("Thinking mode disabled")

    client = APIClient()
    write_lock = threading.Lock()
    output_f = open(output_path, "a", encoding="utf-8")
    done_count = [0]
    failed_ids = []

    def do_one(item):
        try:
            result = infer_one(client, item, args.model, args.temperature,
                               args.max_tokens, system_prompt, extra_body)
            with write_lock:
                output_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                output_f.flush()
                done_count[0] += 1
                if done_count[0] % 50 == 0:
                    logger.info("Progress: %d/%d | failed=%d",
                                done_count[0], len(items_to_run), len(failed_ids))
        except Exception as exc:
            logger.error("Failed for %s: %s", item["id"], exc)
            failed_ids.append(item["id"])

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(do_one, item) for item in items_to_run]
        for f in as_completed(futures):
            f.result()

    output_f.close()
    logger.info("Done. %d predictions saved to %s", done_count[0], output_path)

    if failed_ids:
        err_path = os.path.join(output_dir, "errors.json")
        with open(err_path, "w") as f:
            json.dump(failed_ids, f, indent=2)
        logger.warning("%d failures saved to %s", len(failed_ids), err_path)


if __name__ == "__main__":
    main()
