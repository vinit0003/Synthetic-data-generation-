import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stage1_data_seeding import load_and_prepare_seed_data
from stage2_synthetic_generation import run_synthetic_generation
from stage3_quality_filtering import run_quality_filtering
from stage4_downstream_evaluation import run_downstream_evaluation
from stage5_visualisation import run_visualisation


def main():
    print("\n")
    print("+" + "=" * 62 + "+")
    print("|  SYNTHETIC DATA GENERATION FOR EDUCATIONAL NLP              |")
    print("|  Training Chatbots & AI Tutors                              |")
    print("|  Full Pipeline Execution                                    |")
    print("+" + "=" * 62 + "+")
    print()

    # Stage 1
    train_df, test_df = load_and_prepare_seed_data()

    # Stage 2
    synthetic_df = run_synthetic_generation()

    # Stage 3
    scored_df, filtered_df = run_quality_filtering()

    # Stage 4
    results = run_downstream_evaluation()

    # Stage 5
    run_visualisation()

    # Final summary
    print("+" + "=" * 62 + "+")
    print("|              PIPELINE EXECUTION COMPLETE                    |")
    print("+" + "=" * 62 + "+")
    print()
    print("  Output files:")
    print("    data/seed_data.csv           - Full seed corpus")
    print("    data/train_data.csv          - Training split")
    print("    data/test_data.csv           - Test split")
    print("    data/synthetic_raw.csv       - Unfiltered synthetic data")
    print("    data/synthetic_scored.csv    - Scored synthetic data")
    print("    data/synthetic_filtered.csv  - Quality-filtered synthetic data")
    print("    results/evaluation_results.json  - Performance metrics")
    print("    results/*.png                - Visualisation charts")
    print()


if __name__ == "__main__":
    main()
