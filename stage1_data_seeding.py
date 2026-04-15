import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import random
import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split
import config

random.seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)


def load_and_prepare_seed_data():
    """
    1. Load SQuAD v2 from HuggingFace
    2. Filter for education-related contexts
    3. Sample SEED_SAMPLE_SIZE pairs
    4. Assign difficulty labels
    5. Save seed, train, test CSVs
    """
    print("=" * 60)
    print("  STAGE 1: DATA SEEDING")
    print("=" * 60)

    # ── Step 1: Load from HuggingFace ──
    print("\n[1/4] Loading SQuAD v2 from HuggingFace...")
    dataset = load_dataset(config.SEED_DATASET_NAME, split="train")
    print(f"       Loaded {len(dataset)} raw examples.")

    # ── Step 2: Filter for educational content ──
    print("[2/4] Filtering for education-related Q&A pairs...")
    records = []
    keywords = config.EDUCATION_KEYWORDS

    for item in dataset:
        question = item.get("question", "").strip()
        answers  = item.get("answers", {})
        answer_list = answers.get("text", []) if isinstance(answers, dict) else []
        answer   = answer_list[0].strip() if answer_list else ""
        context  = item.get("context", "").strip()

        # Skip empty / very short
        if not question or not answer or len(answer) < 5:
            continue

        # Keyword filter
        text_blob = (question + " " + context).lower()
        if not any(kw in text_blob for kw in keywords):
            continue

        # Assign difficulty by answer word count
        word_count = len(answer.split())
        if word_count <= 3:
            difficulty = "easy"
        elif word_count <= 10:
            difficulty = "medium"
        else:
            difficulty = "hard"

        records.append({
            "question":   question,
            "answer":     answer,
            "context":    context[:500],
            "difficulty": difficulty,
        })

    print(f"       Found {len(records)} education-related Q&A pairs.")

    # ── Step 3: Sample ──
    print(f"[3/4] Sampling {config.SEED_SAMPLE_SIZE} pairs...")
    df = pd.DataFrame(records)
    if len(df) > config.SEED_SAMPLE_SIZE:
        df = df.sample(n=config.SEED_SAMPLE_SIZE, random_state=config.RANDOM_SEED)
    df = df.reset_index(drop=True)

    os.makedirs(config.DATA_DIR, exist_ok=True)
    df.to_csv(config.SEED_DATA_FILE, index=False)
    print(f"       Saved full seed corpus -> {config.SEED_DATA_FILE}")

    # ── Step 4: 80/20 split ──
    print("[4/4] Splitting into train (80 %) and test (20 %)...")
    train_df, test_df = train_test_split(
        df, test_size=1 - config.TRAIN_SPLIT_RATIO,
        random_state=config.RANDOM_SEED,
    )
    train_df = train_df.reset_index(drop=True)
    test_df  = test_df.reset_index(drop=True)

    train_df.to_csv(config.TRAIN_DATA_FILE, index=False)
    test_df.to_csv(config.TEST_DATA_FILE,  index=False)

    # ── Summary ──
    print(f"\n{'-' * 60}")
    print("  STAGE 1 COMPLETE")
    print(f"{'-' * 60}")
    print(f"  Seed corpus     : {len(df)} samples")
    print(f"  Training split  : {len(train_df)} samples -> {config.TRAIN_DATA_FILE}")
    print(f"  Test split      : {len(test_df)} samples -> {config.TEST_DATA_FILE}")
    print(f"  Difficulty distribution (full seed):")
    for diff, cnt in df["difficulty"].value_counts().items():
        print(f"    {diff:8s}: {cnt}")
    print(f"{'-' * 60}\n")

    return train_df, test_df


if __name__ == "__main__":
    load_and_prepare_seed_data()
