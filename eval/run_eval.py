"""
LEDGER evaluation: compute LED-Score and sub-metrics from predictions vs GT.

LED-Score = Det_F1 × Quality_Score
Quality_Score = (Step_F1 + Onset_Acc + Sev_Score) / 3  [on TP subset]

No API calls — pure local computation.

Usage:
    python eval/run_eval.py --predictions outputs/gpt-5.2/predictions.jsonl
    python eval/run_eval.py --predictions outputs/gpt-5.2/predictions.jsonl --test-file data/test.jsonl
    python run_eval.py --run-sanity   # verify baselines (oracle, all-false, all-true)
"""

import argparse
import json
import logging
import os
import sys

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

SEVERITY_MAP = {"none": 0, "mild": 1, "moderate": 2, "severe": 3}


def load_jsonl(path: str) -> list:
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data


def quadratic_weighted_kappa(y_true: list, y_pred: list, num_classes: int = 4) -> float:
    """Compute QWK for ordinal classification."""
    if not y_true or not y_pred or len(y_true) != len(y_pred):
        return 0.0

    N = len(y_true)

    # Build confusion matrix
    O = [[0] * num_classes for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred):
        O[t][p] += 1

    # Marginals
    row_sum = [sum(O[i]) for i in range(num_classes)]
    col_sum = [sum(O[i][j] for i in range(num_classes)) for j in range(num_classes)]

    # Expected matrix
    E = [[row_sum[i] * col_sum[j] / N for j in range(num_classes)] for i in range(num_classes)]

    # Weight matrix: W[i][j] = (i-j)^2 / (K-1)^2
    max_dist_sq = (num_classes - 1) ** 2
    if max_dist_sq == 0:
        return 0.0

    W = [[(i - j) ** 2 / max_dist_sq for j in range(num_classes)] for i in range(num_classes)]

    # QWK = 1 - sum(W*O) / sum(W*E)
    num = sum(W[i][j] * O[i][j] for i in range(num_classes) for j in range(num_classes))
    den = sum(W[i][j] * E[i][j] for i in range(num_classes) for j in range(num_classes))

    if den == 0:
        return 0.0

    return 1.0 - num / den


def compute_metrics(predictions: list, ground_truths: dict) -> dict:
    """Compute LED-Score and all sub-metrics.

    Args:
        predictions: list of dicts with {id, labels_extracted, extraction_valid}
        ground_truths: dict mapping id -> full record (with 'gt' and 'source')
    """
    # Detection counters
    tp = fp = tn = fn = 0

    # TP subset data
    tp_onset_errors = []
    tp_onset_exact = 0
    tp_onset_at1 = 0
    tp_onset_at3 = 0
    tp_step_tp = tp_step_fp = tp_step_fn = 0
    tp_sev_true = []
    tp_sev_pred = []

    # Global step F1 (all records, for supplementary reporting)
    all_step_tp = all_step_fp = all_step_fn = 0

    # By source
    by_source = {}

    n_total = 0
    n_extracted = 0

    for pred in predictions:
        record_id = pred["id"]
        gt_record = ground_truths.get(record_id)
        if gt_record is None:
            continue

        n_total += 1
        gt = gt_record["gt"]
        source = gt_record.get("source", "unknown")

        if source not in by_source:
            by_source[source] = {"n": 0, "tp": 0, "fp": 0, "tn": 0, "fn": 0,
                                 "tp_step_tp": 0, "tp_step_fp": 0, "tp_step_fn": 0,
                                 "tp_onset_errors": [], "tp_sev_true": [], "tp_sev_pred": []}
        by_source[source]["n"] += 1

        pred_labels = pred.get("labels_extracted")
        extraction_valid = pred.get("extraction_valid", False)

        gt_collapse = gt["has_collapse"]

        # Handle extraction failure
        if not extraction_valid or pred_labels is None:
            if gt_collapse:
                fn += 1
                by_source[source]["fn"] += 1
            else:
                fp += 1
                by_source[source]["fp"] += 1
            continue

        n_extracted += 1
        pred_collapse = pred_labels["has_collapse"]

        # Check completeness: pred=True must have step_judgments
        if pred_collapse and not pred_labels.get("step_judgments"):
            # Incomplete prediction → treat as FN
            if gt_collapse:
                fn += 1
                by_source[source]["fn"] += 1
            else:
                fp += 1
                by_source[source]["fp"] += 1
            continue

        # Detection classification
        if pred_collapse and gt_collapse:
            tp += 1
            by_source[source]["tp"] += 1
        elif pred_collapse and not gt_collapse:
            fp += 1
            by_source[source]["fp"] += 1
        elif not pred_collapse and not gt_collapse:
            tn += 1
            by_source[source]["tn"] += 1
        else:
            fn += 1
            by_source[source]["fn"] += 1

        # TP subset: compute quality metrics
        if pred_collapse and gt_collapse:
            gt_judgments = gt["step_judgments"]
            num_steps = len(gt_judgments)

            # --- Onset ---
            pred_onset = pred_labels.get("collapse_step")
            gt_onset = gt.get("collapse_step")
            if pred_onset is not None and gt_onset is not None:
                pred_onset = max(0, min(pred_onset, num_steps - 1))
                error = abs(pred_onset - gt_onset)
                norm_error = error / max(num_steps - 1, 1)
                tp_onset_errors.append(norm_error)
                by_source[source]["tp_onset_errors"].append(norm_error)
                if error == 0:
                    tp_onset_exact += 1
                if error <= 1:
                    tp_onset_at1 += 1
                if error <= 3:
                    tp_onset_at3 += 1

            # --- Step judgments ---
            pred_judgments = pred_labels.get("step_judgments", {})
            pred_j = {str(k): v for k, v in pred_judgments.items()}
            gt_j = {str(k): v for k, v in gt_judgments.items()}

            for step_key in gt_j:
                gt_is_effective = gt_j[step_key]  # True=effective, False=redundant
                pred_is_effective = pred_j.get(step_key, True)  # default: effective

                gt_is_R = not gt_is_effective
                pred_is_R = not pred_is_effective

                # TP subset step counters
                if gt_is_R and pred_is_R:
                    tp_step_tp += 1
                    by_source[source]["tp_step_tp"] += 1
                elif not gt_is_R and pred_is_R:
                    tp_step_fp += 1
                    by_source[source]["tp_step_fp"] += 1
                elif gt_is_R and not pred_is_R:
                    tp_step_fn += 1
                    by_source[source]["tp_step_fn"] += 1

                # Global step counters
                if gt_is_R and pred_is_R:
                    all_step_tp += 1
                elif not gt_is_R and pred_is_R:
                    all_step_fp += 1
                elif gt_is_R and not pred_is_R:
                    all_step_fn += 1

            # --- Severity ---
            pred_sev = pred_labels.get("severity", "")
            gt_sev = gt.get("severity", "")
            if pred_sev in SEVERITY_MAP and gt_sev in SEVERITY_MAP:
                tp_sev_true.append(SEVERITY_MAP[gt_sev])
                tp_sev_pred.append(SEVERITY_MAP[pred_sev])
                by_source[source]["tp_sev_true"].append(SEVERITY_MAP[gt_sev])
                by_source[source]["tp_sev_pred"].append(SEVERITY_MAP[pred_sev])

        # For non-TP records with valid extraction, still count global steps
        elif not pred_collapse and not gt_collapse:
            # TN: if model outputs step_judgments, count them globally
            gt_judgments = gt["step_judgments"]
            pred_judgments = pred_labels.get("step_judgments", {})
            if pred_judgments:
                pred_j = {str(k): v for k, v in pred_judgments.items()}
                gt_j = {str(k): v for k, v in gt_judgments.items()}
                for step_key in gt_j:
                    gt_is_R = not gt_j[step_key]
                    pred_is_R = not pred_j.get(step_key, True)
                    if gt_is_R and pred_is_R:
                        all_step_tp += 1
                    elif not gt_is_R and pred_is_R:
                        all_step_fp += 1
                    elif gt_is_R and not pred_is_R:
                        all_step_fn += 1

    # ===== Aggregate metrics =====

    # Detection F1
    det_precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    det_recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    det_f1 = 2 * det_precision * det_recall / (det_precision + det_recall) if (det_precision + det_recall) > 0 else 0.0

    # Balanced accuracy
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_acc = (tpr + tnr) / 2

    # Onset Acc (1 - nMAE)
    if tp_onset_errors:
        onset_nmae = sum(tp_onset_errors) / len(tp_onset_errors)
        onset_acc = 1.0 - onset_nmae
        onset_em = tp_onset_exact / len(tp_onset_errors)
        onset_acc_at1 = tp_onset_at1 / len(tp_onset_errors)
        onset_acc_at3 = tp_onset_at3 / len(tp_onset_errors)
    else:
        onset_nmae = onset_acc = onset_em = onset_acc_at1 = onset_acc_at3 = 0.0

    # Step F1 (TP subset)
    step_p = tp_step_tp / (tp_step_tp + tp_step_fp) if (tp_step_tp + tp_step_fp) > 0 else 0.0
    step_r = tp_step_tp / (tp_step_tp + tp_step_fn) if (tp_step_tp + tp_step_fn) > 0 else 0.0
    step_f1 = 2 * step_p * step_r / (step_p + step_r) if (step_p + step_r) > 0 else 0.0

    # Step F1 (all records)
    all_step_p = all_step_tp / (all_step_tp + all_step_fp) if (all_step_tp + all_step_fp) > 0 else 0.0
    all_step_r = all_step_tp / (all_step_tp + all_step_fn) if (all_step_tp + all_step_fn) > 0 else 0.0
    step_f1_all = 2 * all_step_p * all_step_r / (all_step_p + all_step_r) if (all_step_p + all_step_r) > 0 else 0.0

    # Severity QWK
    sev_qwk = quadratic_weighted_kappa(tp_sev_true, tp_sev_pred)
    sev_score = (sev_qwk + 1.0) / 2.0
    sev_em = sum(1 for t, p in zip(tp_sev_true, tp_sev_pred) if t == p) / len(tp_sev_true) if tp_sev_true else 0.0

    # Quality Score
    if tp > 0:
        quality_score = (step_f1 + onset_acc + sev_score) / 3.0
    else:
        quality_score = 0.0

    # LED-Score
    led_score = det_f1 * quality_score

    # By-source LED-Score
    source_metrics = {}
    for src, d in by_source.items():
        s_tp = d["tp"]
        s_fp = d["fp"]
        s_fn = d["fn"]
        s_tn = d["tn"]
        s_det_p = s_tp / (s_tp + s_fp) if (s_tp + s_fp) > 0 else 0.0
        s_det_r = s_tp / (s_tp + s_fn) if (s_tp + s_fn) > 0 else 0.0
        s_det_f1 = 2 * s_det_p * s_det_r / (s_det_p + s_det_r) if (s_det_p + s_det_r) > 0 else 0.0

        s_step_tp = d["tp_step_tp"]
        s_step_fp = d["tp_step_fp"]
        s_step_fn = d["tp_step_fn"]
        s_sp = s_step_tp / (s_step_tp + s_step_fp) if (s_step_tp + s_step_fp) > 0 else 0.0
        s_sr = s_step_tp / (s_step_tp + s_step_fn) if (s_step_tp + s_step_fn) > 0 else 0.0
        s_sf1 = 2 * s_sp * s_sr / (s_sp + s_sr) if (s_sp + s_sr) > 0 else 0.0

        s_onset_errors = d["tp_onset_errors"]
        s_onset_acc = 1.0 - (sum(s_onset_errors) / len(s_onset_errors)) if s_onset_errors else 0.0

        s_sev_qwk = quadratic_weighted_kappa(d["tp_sev_true"], d["tp_sev_pred"])
        s_sev_score = (s_sev_qwk + 1.0) / 2.0

        if s_tp > 0:
            s_quality = (s_sf1 + s_onset_acc + s_sev_score) / 3.0
        else:
            s_quality = 0.0
        s_ec = s_det_f1 * s_quality

        source_metrics[src] = {
            "n": d["n"],
            "led_score": round(s_ec, 4),
            "det_f1": round(s_det_f1, 4),
            "step_f1": round(s_sf1, 4),
            "onset_acc": round(s_onset_acc, 4),
            "sev_qwk": round(s_sev_qwk, 4),
        }

    return {
        "n_samples": n_total,
        "n_extracted": n_extracted,
        "extraction_rate": round(n_extracted / n_total, 4) if n_total > 0 else 0.0,
        "n_tp": tp,
        "led_score": round(led_score, 4),
        "det_f1": round(det_f1, 4),
        "det_precision": round(det_precision, 4),
        "det_recall": round(det_recall, 4),
        "balanced_acc": round(balanced_acc, 4),
        "onset_acc": round(onset_acc, 4),
        "onset_em": round(onset_em, 4),
        "onset_acc_at1": round(onset_acc_at1, 4),
        "onset_acc_at3": round(onset_acc_at3, 4),
        "onset_nmae": round(onset_nmae, 4),
        "step_f1": round(step_f1, 4),
        "step_f1_all": round(step_f1_all, 4),
        "sev_qwk": round(sev_qwk, 4),
        "sev_em": round(sev_em, 4),
        "sev_score": round(sev_score, 4),
        "quality_score": round(quality_score, 4),
        "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "by_source": source_metrics,
    }


def print_report(metrics: dict, model_name: str):
    print()
    print("=" * 70)
    print(f"  LEDGER EVALUATION: {model_name}")
    print("=" * 70)
    print()
    print(f"  Samples: {metrics['n_samples']}  |  Extracted: {metrics['extraction_rate']:.1%}  |  TP: {metrics['n_tp']}")
    print()
    print("  --- Primary Metric ---")
    print(f"  LED-Score = {metrics['led_score']:.4f}")
    print(f"    = Det_F1({metrics['det_f1']:.3f}) * Quality({metrics['quality_score']:.3f})")
    print()
    print("  --- Detection (全集 N={}) ---".format(metrics['n_samples']))
    c = metrics["confusion"]
    print(f"  Precision: {metrics['det_precision']:.4f}  Recall: {metrics['det_recall']:.4f}  F1: {metrics['det_f1']:.4f}  BAcc: {metrics['balanced_acc']:.4f}")
    print(f"  TP={c['TP']}  FP={c['FP']}  TN={c['TN']}  FN={c['FN']}")
    print()
    print(f"  --- Onset (TP 子集 N={metrics['n_tp']}) ---")
    print(f"  Acc(1-nMAE): {metrics['onset_acc']:.4f}  nMAE: {metrics['onset_nmae']:.4f}")
    print(f"  EM: {metrics['onset_em']:.4f}  Acc@1: {metrics['onset_acc_at1']:.4f}  Acc@3: {metrics['onset_acc_at3']:.4f}")
    print()
    print(f"  --- Step F1 (TP 子集) ---")
    print(f"  micro-F1(R): {metrics['step_f1']:.4f}  |  micro-F1(R, all): {metrics['step_f1_all']:.4f}")
    print()
    print(f"  --- Severity (TP 子集 N={len([1 for _ in range(metrics['n_tp'])])} with valid sev) ---")
    print(f"  QWK: {metrics['sev_qwk']:.4f}  EM: {metrics['sev_em']:.4f}  Score((QWK+1)/2): {metrics['sev_score']:.4f}")
    print()
    print("  --- By Source ---")
    print(f"  {'Source':<25} {'N':>4} {'LED':>7} {'Det-F1':>7} {'Step':>7} {'Onset':>7} {'Sev':>7}")
    print(f"  {'-'*25} {'-'*4} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
    for src, m in sorted(metrics["by_source"].items(), key=lambda x: -x[1]["led_score"]):
        print(f"  {src:<25} {m['n']:>4} {m['led_score']:>7.4f} {m['det_f1']:>7.4f} {m['step_f1']:>7.4f} {m['onset_acc']:>7.4f} {m['sev_qwk']:>7.4f}")
    print()
    print("=" * 70)


def run_sanity_check():
    """Verify LED-Score against trivial baselines."""
    print("\n" + "=" * 70)
    print("  LED-Score Sanity Check (Trivial Baselines)")
    print("=" * 70 + "\n")

    test_data = load_jsonl(config.TEST_FILE)
    gt_map = {r["id"]: r for r in test_data}

    # --- Oracle: perfect predictions ---
    oracle_preds = []
    for r in test_data:
        gt = r["gt"]
        oracle_preds.append({
            "id": r["id"],
            "labels_extracted": {
                "has_collapse": gt["has_collapse"],
                "collapse_step": gt.get("collapse_step"),
                "step_judgments": gt.get("step_judgments", {}),
                "severity": gt.get("severity", "none"),
            },
            "extraction_valid": True,
        })
    oracle_m = compute_metrics(oracle_preds, gt_map)
    print(f"  [Oracle]     LED-Score = {oracle_m['led_score']:.4f}  (expected: 1.0000)")
    assert abs(oracle_m["led_score"] - 1.0) < 0.001, f"Oracle failed: {oracle_m['led_score']}"

    # --- All False + All E ---
    all_false_preds = []
    for r in test_data:
        all_false_preds.append({
            "id": r["id"],
            "labels_extracted": {
                "has_collapse": False,
                "collapse_step": None,
                "step_judgments": {k: True for k in r["gt"]["step_judgments"]},
                "severity": "none",
            },
            "extraction_valid": True,
        })
    all_false_m = compute_metrics(all_false_preds, gt_map)
    print(f"  [All False]  LED-Score = {all_false_m['led_score']:.4f}  (expected: 0.0000)")
    assert all_false_m["led_score"] == 0.0, f"All-False failed: {all_false_m['led_score']}"

    # --- All True + All R ---
    import random
    random.seed(42)
    all_true_preds = []
    for r in test_data:
        steps = r["gt"]["step_judgments"]
        num_steps = len(steps)
        all_true_preds.append({
            "id": r["id"],
            "labels_extracted": {
                "has_collapse": True,
                "collapse_step": random.randint(0, num_steps - 1),
                "step_judgments": {k: False for k in steps},
                "severity": random.choice(["mild", "moderate", "severe"]),
            },
            "extraction_valid": True,
        })
    all_true_m = compute_metrics(all_true_preds, gt_map)
    print(f"  [All True]   LED-Score = {all_true_m['led_score']:.4f}  (expected: ~0.27)")
    print(f"               Det_F1={all_true_m['det_f1']:.3f} Quality={all_true_m['quality_score']:.3f}")

    print("\n  All sanity checks passed!")
    print(f"    Oracle:    {oracle_m['led_score']:.4f}")
    print(f"    All False: {all_false_m['led_score']:.4f}")
    print(f"    All True:  {all_true_m['led_score']:.4f}")
    print(f"    Effective range: [{all_true_m['led_score']:.2f}, 1.00]")
    print()


def main():
    parser = argparse.ArgumentParser(description="LEDGER: compute evaluation metrics")
    parser.add_argument("--predictions", default=None, help="Path to predictions.jsonl")
    parser.add_argument("--test-file", default=None, help="Path to test.jsonl (with GT)")
    parser.add_argument("--output-dir", default=None, help="Where to save metrics.json")
    parser.add_argument("--model-name", default=None, help="Model name for report header")
    parser.add_argument("--run-sanity", action="store_true", help="Run baseline sanity checks")
    args = parser.parse_args()

    if args.run_sanity:
        run_sanity_check()
        return

    if not args.predictions:
        parser.error("--predictions is required (or use --run-sanity)")

    test_file = args.test_file or config.TEST_FILE
    if not os.path.exists(test_file):
        logger.error("Test file not found: %s", test_file)
        sys.exit(1)
    if not os.path.exists(args.predictions):
        logger.error("Predictions file not found: %s", args.predictions)
        sys.exit(1)

    logger.info("Loading test data from %s", test_file)
    test_data = load_jsonl(test_file)
    gt_map = {r["id"]: r for r in test_data}
    logger.info("Loaded %d GT records", len(gt_map))

    logger.info("Loading predictions from %s", args.predictions)
    predictions = load_jsonl(args.predictions)
    logger.info("Loaded %d predictions", len(predictions))

    prediction_ids = [p["id"] for p in predictions]
    missing_ids = set(gt_map) - set(prediction_ids)
    unexpected_ids = set(prediction_ids) - set(gt_map)
    duplicate_count = len(prediction_ids) - len(set(prediction_ids))
    if missing_ids or unexpected_ids or duplicate_count:
        parser.error(
            f"Predictions must cover the test set once: "
            f"{len(missing_ids)} missing, {len(unexpected_ids)} unexpected, "
            f"{duplicate_count} duplicate IDs"
        )

    metrics = compute_metrics(predictions, gt_map)

    model_name = args.model_name or os.path.basename(os.path.dirname(args.predictions))
    metrics["model"] = model_name

    print_report(metrics, model_name)

    output_dir = args.output_dir or os.path.dirname(args.predictions)
    os.makedirs(output_dir, exist_ok=True)
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info("Metrics saved to %s", metrics_path)


if __name__ == "__main__":
    main()
