"""
Non-LLM baselines for latent-efficiency-degradation detection.

Three families, all operating on the parsed step sequence of a trajectory and
emitting the same label schema as the LLM evaluators, so that run_eval.py can
score them unchanged:

  1. lexical   -- consecutive-step n-gram overlap (Jaccard on token 4-grams)
                  + exact tool-call duplication
  2. entropy   -- per-step token entropy and type-token ratio (lexical diversity)
  3. tfidf     -- context similarity: cosine between a step's character n-gram
                  vector and the concatenation of all preceding steps

Each method produces a scalar "redundancy score" per step. A step is declared
redundant when its score exceeds a threshold; a trajectory is declared
degraded when the number of non-trivial redundant steps reaches a second
threshold. Thresholds are fitted on the training split and then
applied unchanged to the test split -- no test-set tuning.

Usage:
    python run_baselines.py --fit          # fit thresholds on train split
    python run_baselines.py --eval         # write predictions for test split
    python run_baselines.py --fit --eval
"""

import argparse
import json
import math
import os
import re
from collections import Counter

import config

STEP_RE = re.compile(r"^Step\s+(\d+)\s*\[(\w+)\]:\s?(.*)$", re.MULTILINE)
TOOL_RE = re.compile(r"工具调用[:：]\s*([A-Za-z_][\w\.]*)\s*\(([^\n]*)")
ENGLISH_TOOL_RE = re.compile(r"Tool call[:：]\s*([A-Za-z_][\w\.]*)\s*\(([^\n]*)", re.IGNORECASE)

TRIVIAL_STEP_TYPES = {"user", "system"}


# ---------------------------------------------------------------- parsing

def parse_steps(text: str) -> list:
    """Split raw input into per-step dicts: {idx, role, content, tools}."""
    text = text.replace("\\n", "\n")
    matches = list(STEP_RE.finditer(text))
    steps = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[m.end():end].strip()
        tools = [name for name, _ in TOOL_RE.findall(content)]
        tools += [f"{name}({arguments.strip()}"
                  for name, arguments in ENGLISH_TOOL_RE.findall(content)]
        steps.append({
            "idx": int(m.group(1)),
            "role": m.group(2).lower(),
            "content": content,
            "tools": tools,
        })
    return steps


def tokenize(s: str) -> list:
    s = s.lower()
    toks = re.findall(r"[a-z0-9_]+", s)
    toks += list(re.findall(r"[一-鿿]", s))
    return toks


def ngrams(toks: list, n: int = 4) -> set:
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def char_ngrams(s: str, n: int = 5) -> Counter:
    s = re.sub(r"\s+", " ", s.lower())
    if len(s) < n:
        return Counter({s: 1}) if s else Counter()
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


# ---------------------------------------------------------------- method 1

def lexical_scores(steps: list) -> list:
    """Jaccard overlap of token 4-grams with the immediately preceding step,
    boosted to 1.0 on exact tool-call duplication."""
    prev_ng = None
    prev_tools = None
    out = []
    for st in steps:
        ng = ngrams(tokenize(st["content"]))
        if prev_ng is None:
            out.append(0.0)
        else:
            inter = len(ng & prev_ng)
            union = len(ng | prev_ng)
            jac = inter / union if union else 1.0
            dup = 1.0 if (st["tools"] and prev_tools and set(st["tools"]) == set(prev_tools)) else 0.0
            out.append(max(jac, dup))
        prev_ng, prev_tools = ng, set(st["tools"])
    return out


# ---------------------------------------------------------------- method 2

def entropy_scores(steps: list) -> list:
    """Low token entropy and low type-token ratio => low information step."""
    out = []
    for st in steps:
        toks = tokenize(st["content"])
        if len(toks) < 3:
            out.append(1.0)
            continue
        cnt = Counter(toks)
        total = len(toks)
        ent = -sum((c / total) * math.log(c / total + 1e-12) for c in cnt.values())
        ent_norm = ent / math.log(len(cnt) + 1) if len(cnt) > 1 else 0.0
        ttr = len(cnt) / total
        out.append(1.0 - (0.5 * ent_norm + 0.5 * ttr))
    return out


# ---------------------------------------------------------------- method 3

def tfidf_scores(steps: list) -> list:
    """Cosine similarity between a step's char 5-gram vector and the prior context."""
    vecs = [char_ngrams(st["content"]) for st in steps]
    out = []
    ctx = Counter()
    for v in vecs:
        if not ctx or not v:
            out.append(0.0)
        else:
            dot = sum(c * ctx[k] for k, c in v.items() if k in ctx)
            nv = math.sqrt(sum(c * c for c in v.values()))
            nc = math.sqrt(sum(c * c for c in ctx.values()))
            out.append(dot / (nv * nc) if nv and nc else 0.0)
        ctx = ctx + v
    return out


METHODS = {
    "lexical": lexical_scores,
    "entropy": entropy_scores,
    "tfidf": tfidf_scores,
}


# ---------------------------------------------------------------- scoring

def score_record(rec: dict, method: str, step_thr: float, count_thr: int,
                 sev_cutoffs=(0.4, 0.7)) -> dict:
    """Apply one baseline to one record; return eval-compatible labels."""
    steps = parse_steps(rec["input"])
    if not steps:
        return {"id": rec["id"], "output": "", "labels_extracted": None,
                "extraction_valid": False}

    raw = METHODS[method](steps)
    judged = []          # (step_idx, is_redundant)
    for st, s in zip(steps, raw):
        if st["role"] in TRIVIAL_STEP_TYPES:
            judged.append((st["idx"], False))
            continue
        judged.append((st["idx"], s >= step_thr))

    n_red = sum(1 for _, r in judged if r)
    has_collapse = n_red >= count_thr

    if has_collapse:
        red_idx = [i for i, r in judged if r]
        onset = min(red_idx)
        frac = n_red / max(len(steps), 1)
        if frac < sev_cutoffs[0]:
            severity = "mild"
        elif frac < sev_cutoffs[1]:
            severity = "moderate"
        else:
            severity = "severe"
    else:
        onset = None
        severity = "none"

    labels = {
        "has_collapse": has_collapse,
        "collapse_step": onset,
        "step_judgments": {str(i): (not r) for i, r in judged},
        "severity": severity,
    }
    return {"id": rec["id"], "output": json.dumps(labels, ensure_ascii=False),
            "labels_extracted": labels, "extraction_valid": True}


# ---------------------------------------------------------------- driver

def load(path: str) -> list:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def fit_thresholds(records: list, method: str) -> dict:
    """Grid-search step/count thresholds maximizing degradation detection F1."""
    step_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    count_grid = [1, 2, 3, 4]

    precomputed = []
    for rec in records:
        steps = parse_steps(rec["input"])
        if not steps:
            continue
        raw = METHODS[method](steps)
        scores = [s for st, s in zip(steps, raw) if st["role"] not in TRIVIAL_STEP_TYPES]
        precomputed.append((scores, rec["gt"]["has_collapse"]))

    best = None
    for st_t in step_grid:
        for cnt_t in count_grid:
            tp = fp = fn = 0
            for scores, gt in precomputed:
                pred = sum(1 for s in scores if s >= st_t) >= cnt_t
                if pred and gt:
                    tp += 1
                elif pred and not gt:
                    fp += 1
                elif gt and not pred:
                    fn += 1
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            if best is None or f1 > best["f1"]:
                best = {"step_thr": st_t, "count_thr": cnt_t,
                        "f1": f1, "precision": p, "recall": r}
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--train-file", default=config.TRAIN_FILE)
    ap.add_argument("--test-file", default=config.TEST_FILE)
    ap.add_argument("--out", default=os.path.join(config.RESULTS_DIR, "baselines"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    fitted = {}
    if args.fit:
        train = load(args.train_file)
        for m in METHODS:
            fitted[m] = fit_thresholds(train, m)
            f = fitted[m]
            print(f"[fit] {m:<8} step_thr={f['step_thr']} count_thr={f['count_thr']} "
                  f"F1={f['f1']:.4f} P={f['precision']:.4f} R={f['recall']:.4f}")
        with open(os.path.join(args.out, "thresholds.json"), "w") as fh:
            json.dump(fitted, fh, indent=2)

    if args.eval:
        cache = os.path.join(args.out, "thresholds.json")
        use = fitted or json.load(open(cache))
        test = load(args.test_file)
        for m, th in use.items():
            preds = [score_record(r, m, th["step_thr"], th["count_thr"]) for r in test]
            path = os.path.join(args.out, f"{m}.predictions.jsonl")
            with open(path, "w", encoding="utf-8") as fh:
                for p in preds:
                    fh.write(json.dumps(p, ensure_ascii=False) + "\n")
            print(f"[eval] wrote {path}")


if __name__ == "__main__":
    main()
