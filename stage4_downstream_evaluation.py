import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
import json
import config

np.random.seed(config.RANDOM_SEED)


def prepare_features(df):
    """Combine question + answer as model input text."""
    texts  = (df["question"] + " " + df["answer"]).tolist()
    labels = df["difficulty"].tolist()
    return texts, labels


def train_and_evaluate(train_texts, train_labels, test_texts, test_labels, name):
    """Train TF-IDF + LR, return metrics dict."""
    vec = TfidfVectorizer(max_features=5000, stop_words="english")
    X_train = vec.fit_transform(train_texts)
    X_test  = vec.transform(test_texts)

    clf = LogisticRegression(
        max_iter=config.CLASSIFIER_MAX_ITER,
        random_state=config.RANDOM_SEED,
        solver="lbfgs",
    )
    clf.fit(X_train, train_labels)
    preds = clf.predict(X_test)

    acc = accuracy_score(test_labels, preds)
    f1  = f1_score(test_labels, preds, average="macro", zero_division=0)
    report = classification_report(test_labels, preds, zero_division=0, output_dict=True)

    return {
        "condition":   name,
        "accuracy":    round(acc, 4),
        "f1_macro":    round(f1, 4),
        "train_size":  len(train_texts),
        "test_size":   len(test_texts),
        "report":      report,
        "predictions": preds.tolist(),
    }


def run_downstream_evaluation():
    """Run all three conditions and compare."""
    print("=" * 60)
    print("  STAGE 4: DOWNSTREAM EVALUATION")
    print("=" * 60)

    print("\n[1/4] Loading datasets...")
    train_df        = pd.read_csv(config.TRAIN_DATA_FILE)
    test_df         = pd.read_csv(config.TEST_DATA_FILE)
    synthetic_raw   = pd.read_csv(config.SYNTHETIC_RAW_FILE)
    synthetic_filt  = pd.read_csv(config.SYNTHETIC_FILTERED_FILE)

    test_texts, test_labels = prepare_features(test_df)

    print(f"       Real train    : {len(train_df)} samples")
    print(f"       Real test     : {len(test_df)} samples")
    print(f"       Synthetic raw : {len(synthetic_raw)} samples")
    print(f"       Synthetic filt: {len(synthetic_filt)} samples")

    results = []

    # ── Condition 1: Baseline ──
    print("\n[2/4] CONDITION 1: Real data only (baseline)...")
    t1, l1 = prepare_features(train_df)
    r1 = train_and_evaluate(t1, l1, test_texts, test_labels, "Condition 1: Real Only")
    results.append(r1)
    print(f"       Accuracy: {r1['accuracy']:.4f} | F1: {r1['f1_macro']:.4f}")

    # ── Condition 2: Real + Unfiltered ──
    print("[3/4] CONDITION 2: Real + Unfiltered synthetic...")
    combined_raw = pd.concat(
        [train_df, synthetic_raw[["question", "answer", "difficulty"]]],
        ignore_index=True,
    )
    t2, l2 = prepare_features(combined_raw)
    r2 = train_and_evaluate(t2, l2, test_texts, test_labels, "Condition 2: Real + Unfiltered")
    results.append(r2)
    print(f"       Accuracy: {r2['accuracy']:.4f} | F1: {r2['f1_macro']:.4f}")

    # ── Condition 3: Real + Filtered ──
    print("[4/4] CONDITION 3: Real + Filtered synthetic...")
    combined_filt = pd.concat(
        [train_df, synthetic_filt[["question", "answer", "difficulty"]]],
        ignore_index=True,
    )
    t3, l3 = prepare_features(combined_filt)
    r3 = train_and_evaluate(t3, l3, test_texts, test_labels, "Condition 3: Real + Filtered")
    results.append(r3)
    print(f"       Accuracy: {r3['accuracy']:.4f} | F1: {r3['f1_macro']:.4f}")

    # ── Improvements ──
    imp_baseline    = r3["f1_macro"] - r1["f1_macro"]
    imp_unfiltered  = r3["f1_macro"] - r2["f1_macro"]

    # ── Save ──
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    summary = {
        "conditions": [
            {"name": r["condition"], "accuracy": r["accuracy"],
             "f1_macro": r["f1_macro"], "train_size": r["train_size"]}
            for r in results
        ],
        "improvements": {
            "filtered_vs_baseline_f1":          round(imp_baseline, 4),
            "filtered_vs_unfiltered_f1":        round(imp_unfiltered, 4),
            "filtered_vs_baseline_pct_points":  round(imp_baseline * 100, 2),
            "filtered_vs_unfiltered_pct_points": round(imp_unfiltered * 100, 2),
        },
    }

    with open(config.EVALUATION_RESULTS_FILE, "w") as f:
        json.dump(summary, f, indent=2)

    for r in results:
        safe = r["condition"].replace(" ", "_").replace(":", "").replace("+", "")
        with open(f"{config.RESULTS_DIR}/{safe}_report.json", "w") as f:
            json.dump(r["report"], f, indent=2)

    # ── Print summary ──
    print(f"\n{'=' * 60}")
    print("  STAGE 4 COMPLETE — RESULTS COMPARISON")
    print(f"{'=' * 60}")
    print(f"\n  {'Condition':<35s} {'Train':>7s} {'Accuracy':>10s} {'F1 (macro)':>12s}")
    print(f"  {'-' * 64}")
    for r in results:
        print(f"  {r['condition']:<35s} {r['train_size']:>7d} "
              f"{r['accuracy']:>10.4f} {r['f1_macro']:>12.4f}")
    print(f"  {'-' * 64}")
    print(f"\n  Filtered vs Baseline   : {imp_baseline*100:+.2f} pp (F1)")
    print(f"  Filtered vs Unfiltered : {imp_unfiltered*100:+.2f} pp (F1)")
    print(f"\n  Results saved -> {config.EVALUATION_RESULTS_FILE}")
    print(f"{'=' * 60}\n")

    return summary


if __name__ == "__main__":
    run_downstream_evaluation()
