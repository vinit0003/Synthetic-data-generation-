import os

# ── Random seed (fixed for reproducibility) ──
RANDOM_SEED = 42

# ── Gemini API Key ──
GEMINI_API_KEY = os.getenv(
    "GEMINI_API_KEY",
    "AIzaSyDEZHWMI12FkNTQEb1fBzXGZlW0IRTTYY0"
)

# ── Stage 1: Data Seeding ──
# Using SQuAD v2 from HuggingFace, filtered for educational topics
SEED_DATASET_NAME = "rajpurkar/squad_v2"
SEED_SAMPLE_SIZE = 500          # Total seed Q&A pairs to extract
TRAIN_SPLIT_RATIO = 0.80        # 80 % train, 20 % test

# Education-domain keyword filter applied to SQuAD contexts
EDUCATION_KEYWORDS = [
    # Core AI / CS terms
    "artificial intelligence", "machine learning", "deep learning",
    "neural network", "natural language processing", "nlp",
    "algorithm", "computer science", "data science",
    "reinforcement learning", "supervised learning", "unsupervised learning",
    # Education terms
    "university", "student", "professor", "education", "curriculum",
    "academic", "research", "study", "school", "college",
    "teaching", "learning", "science", "mathematics", "engineering",
    "physics", "chemistry", "biology", "history", "literature",
]

# ── Stage 2: Synthetic Generation (Gemini API) ──
GEMINI_MODEL = "gemini-2.0-flash"
VARIATIONS_PER_SEED = 3         # 3 synthetic Q&A variations per seed
API_RATE_LIMIT_DELAY = 2        # seconds between API calls

# ── Stage 3: Quality Filtering (4-dimension scoring) ──
# Dimension 1 — Length Appropriateness
LENGTH_MIN = 20                 # min combined char length (Q + A)
LENGTH_MAX = 500                # max combined char length

# Dimension 2 — Grammar Correctness
GRAMMAR_MAX_ERRORS = 3          # >= 3 errors → score 0

# Dimension 3 — Educational Relevance (sentence-transformer)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
REFERENCE_SENTENCES = [
    "What is the main concept discussed in this educational passage?",
    "Explain the key ideas and principles covered in this lesson.",
    "This question assesses student understanding of the subject matter.",
    "Summarise the most important educational information from the text.",
    "How does this topic relate to broader academic knowledge?",
]

# Dimension 4 — Diversity
DIVERSITY_WINDOW = 20           # compare against 20 most-recent accepted
DIVERSITY_REJECT_THRESHOLD = 0.95  # auto-reject if similarity > 0.95

# Composite Score Weights
WEIGHT_LENGTH = 0.15
WEIGHT_GRAMMAR = 0.25
WEIGHT_RELEVANCE = 0.35
WEIGHT_DIVERSITY = 0.25

# Acceptance threshold
COMPOSITE_THRESHOLD = 0.50

# ── Stage 4: Downstream Evaluation ──
CLASSIFIER_MAX_ITER = 1000      # Logistic Regression max iterations

# ── File paths ──
DATA_DIR = "data"
RESULTS_DIR = "results"
SEED_DATA_FILE = f"{DATA_DIR}/seed_data.csv"
TRAIN_DATA_FILE = f"{DATA_DIR}/train_data.csv"
TEST_DATA_FILE = f"{DATA_DIR}/test_data.csv"
SYNTHETIC_RAW_FILE = f"{DATA_DIR}/synthetic_raw.csv"
SYNTHETIC_SCORED_FILE = f"{DATA_DIR}/synthetic_scored.csv"
SYNTHETIC_FILTERED_FILE = f"{DATA_DIR}/synthetic_filtered.csv"
EVALUATION_RESULTS_FILE = f"{RESULTS_DIR}/evaluation_results.json"
