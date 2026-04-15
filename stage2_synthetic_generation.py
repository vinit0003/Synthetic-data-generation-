import sys, os, warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="google.generativeai")
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import json
import time
import random
import config

random.seed(config.RANDOM_SEED)

# ── Few-shot prompt template ──
GENERATION_PROMPT = """You are an expert educational content creator designing Q&A materials for training AI tutors and educational chatbots.

Given a seed question-answer pair from an educational context, generate exactly {n} NEW question-answer variations that could be used to train an educational chatbot or AI tutor.

RULES:
- Each variation must be educationally relevant and pedagogically sound
- Each must be linguistically distinct from the seed (rephrased, not copied)
- Include a difficulty label: easy, medium, or hard
- Questions should test comprehension, analysis, or critical thinking
- Answers should be 1-3 sentences, clear, accurate, and instructive
- Return ONLY a valid JSON array, no extra text or markdown

SEED EXAMPLE:
Question: {seed_question}
Answer: {seed_answer}

OUTPUT FORMAT (return ONLY this JSON array):
[
  {{"question": "...", "answer": "...", "difficulty": "easy|medium|hard"}},
  {{"question": "...", "answer": "...", "difficulty": "easy|medium|hard"}},
  {{"question": "...", "answer": "...", "difficulty": "easy|medium|hard"}}
]"""


def generate_with_gemini(seed_question, seed_answer, api_key):
    """Call Gemini API for one seed sample. Returns list of dicts or 'INVALID_KEY'."""
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(config.GEMINI_MODEL)

    prompt = GENERATION_PROMPT.format(
        n=config.VARIATIONS_PER_SEED,
        seed_question=seed_question,
        seed_answer=seed_answer,
    )

    try:
        response = model.generate_content(prompt)
        raw = response.text.strip()

        # Strip markdown code fences if present
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:-1])

        return json.loads(raw)

    except Exception as e:
        msg = str(e)
        print(f"       [WARNING] API error: {msg[:120]}")
        if "API_KEY_INVALID" in msg or "API key not valid" in msg:
            return "INVALID_KEY"
        if "ResourceExhausted" in msg or "429" in msg or "quota" in msg.lower():
            return "QUOTA_EXHAUSTED"
        return []


# ── Diverse simulation templates ──
_Q_TEMPLATES = [
    "Can you explain {topic}?",
    "What is the significance of {topic} in this context?",
    "How does {topic} relate to the broader subject discussed?",
    "Describe the key aspects of {topic}.",
    "Why is {topic} considered important in this field?",
    "What would happen if {topic} were different?",
    "Compare and contrast {topic} with related concepts.",
    "In your own words, summarise {topic}.",
    "What evidence supports the idea that {topic}?",
    "How might a student apply knowledge of {topic}?",
    "Evaluate the role of {topic} in the passage.",
    "What are the practical implications of {topic}?",
]

_A_EXTENSIONS = [
    "This is significant because it underpins many related concepts in the field.",
    "Understanding this helps students connect theory with real-world applications.",
    "This knowledge is foundational for more advanced study in the subject.",
    "Researchers have emphasised the importance of this in recent academic literature.",
    "This concept is frequently tested in educational assessments at the postgraduate level.",
    "A deeper grasp of this idea enables critical analysis of related topics.",
    "This forms a cornerstone of the curriculum in many university programmes.",
    "Students who master this concept tend to perform better in applied problem-solving.",
    "The pedagogical value of this topic lies in its cross-disciplinary relevance.",
    "This is a key area where theoretical understanding meets practical skill development.",
    "Educators often use this concept to bridge introductory and advanced coursework.",
    "Grasping this idea is essential for engaging with current research in the discipline.",
]


def _extract_topic(question):
    """Extract a meaningful topic phrase from the seed question."""
    q = question.strip().rstrip("?")
    # Remove common question prefixes
    for prefix in ["What is", "What are", "Who is", "Who are", "How does",
                   "How do", "How is", "Why is", "Why does", "When did",
                   "When was", "Where is", "Where did", "Which", "What"]:
        if q.lower().startswith(prefix.lower()):
            q = q[len(prefix):].strip()
            break
    # Ensure we have something meaningful
    return q if len(q) > 5 else question.rstrip("?")


def generate_simulated(seed_question, seed_answer, index):
    """Produce diverse synthetic Q&A by combining templates with seed content."""
    difficulties = ["easy", "medium", "hard"]
    topic = _extract_topic(seed_question)
    variations = []

    for i in range(config.VARIATIONS_PER_SEED):
        diff = difficulties[i % 3]
        # Pick different templates using index + i to ensure variety across seeds
        q_idx = (index * config.VARIATIONS_PER_SEED + i) % len(_Q_TEMPLATES)
        a_idx = (index * config.VARIATIONS_PER_SEED + i) % len(_A_EXTENSIONS)

        new_q = _Q_TEMPLATES[q_idx].format(topic=topic)
        new_a = f"{seed_answer} {_A_EXTENSIONS[a_idx]}"

        variations.append({
            "question": new_q,
            "answer": new_a,
            "difficulty": diff,
        })
    return variations


def run_synthetic_generation():
    """Main generation pipeline."""
    print("=" * 60)
    print("  STAGE 2: SYNTHETIC DATA GENERATION")
    print("=" * 60)

    # ── Load training seeds ──
    print("\n[1/3] Loading training seed data...")
    train_df = pd.read_csv(config.TRAIN_DATA_FILE)
    print(f"       Loaded {len(train_df)} seed samples.")

    # ── API key check ──
    api_key = config.GEMINI_API_KEY
    use_api = bool(api_key and api_key != "YOUR_API_KEY_HERE")

    if use_api:
        print("[2/3] Generating via Gemini API...")
        print(f"       Model            : {config.GEMINI_MODEL}")
        print(f"       Variations/seed  : {config.VARIATIONS_PER_SEED}")
        print(f"       Rate-limit delay : {config.API_RATE_LIMIT_DELAY}s")
    else:
        print("[2/3] No valid API key — using SIMULATION MODE.")

    # ── Generate ──
    all_synthetic = []
    total = len(train_df)

    for idx, row in train_df.iterrows():
        seed_q = row["question"]
        seed_a = row["answer"]

        if use_api:
            variations = generate_with_gemini(seed_q, seed_a, api_key)
            if variations == "INVALID_KEY":
                print("       [FALLBACK] Invalid API key — switching to simulation.")
                use_api = False
                variations = generate_simulated(seed_q, seed_a, idx)
            elif variations == "QUOTA_EXHAUSTED":
                print("       [FALLBACK] API quota exhausted — switching to simulation.")
                use_api = False
                variations = generate_simulated(seed_q, seed_a, idx)
            else:
                time.sleep(config.API_RATE_LIMIT_DELAY)
        else:
            variations = generate_simulated(seed_q, seed_a, idx)

        for var in variations:
            all_synthetic.append({
                "question":   var.get("question", ""),
                "answer":     var.get("answer", ""),
                "difficulty": var.get("difficulty", "medium"),
                "seed_index": idx,
            })

        if (idx + 1) % 50 == 0 or idx == total - 1:
            print(f"       Processed {idx + 1}/{total} seeds -> "
                  f"{len(all_synthetic)} synthetic samples")

    # ── Fallback if API returned nothing ──
    if len(all_synthetic) == 0:
        print("       [FALLBACK] 0 results — full simulation.")
        for idx, row in train_df.iterrows():
            for var in generate_simulated(row["question"], row["answer"], idx):
                all_synthetic.append({
                    "question":   var.get("question", ""),
                    "answer":     var.get("answer", ""),
                    "difficulty": var.get("difficulty", "medium"),
                    "seed_index": idx,
                })

    # ── Save ──
    print("[3/3] Saving raw synthetic dataset...")
    synthetic_df = pd.DataFrame(all_synthetic)

    if len(synthetic_df) > 0 and "question" in synthetic_df.columns:
        synthetic_df = synthetic_df[
            (synthetic_df["question"].str.len() > 5) &
            (synthetic_df["answer"].str.len() > 5)
        ].reset_index(drop=True)

    os.makedirs(config.DATA_DIR, exist_ok=True)
    synthetic_df.to_csv(config.SYNTHETIC_RAW_FILE, index=False)

    # ── Summary ──
    print(f"\n{'-' * 60}")
    print("  STAGE 2 COMPLETE")
    print(f"{'-' * 60}")
    print(f"  Seeds processed       : {total}")
    print(f"  Synthetic samples     : {len(synthetic_df)}")
    print(f"  Mode                  : {'Gemini API' if use_api else 'Simulation'}")
    print(f"  Output                : {config.SYNTHETIC_RAW_FILE}")
    if len(synthetic_df) > 0:
        print(f"  Difficulty distribution:")
        for diff, cnt in synthetic_df["difficulty"].value_counts().items():
            print(f"    {diff:8s}: {cnt}")
    print(f"{'-' * 60}\n")

    return synthetic_df


if __name__ == "__main__":
    run_synthetic_generation()
