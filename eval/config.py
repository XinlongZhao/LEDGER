"""Local paths and environment-based API settings for the release bundle."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TRAIN_FILE = str(ROOT / "data" / "train.jsonl")
TEST_FILE = str(ROOT / "data" / "test.jsonl")
RESULTS_DIR = str(ROOT / "outputs")

API_KEY = os.getenv("LEDGER_API_KEY") or os.getenv("OPENAI_API_KEY") or "EMPTY"
API_BASE_URL = os.getenv("LEDGER_API_BASE")
DEFAULT_CONCURRENCY = 4
TEMPERATURE = 0.1
MAX_TOKENS = 16000
TIMEOUT = 600
MAX_RETRIES = 3
RETRY_DELAY = 5
