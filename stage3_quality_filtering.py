import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import config

np.random.seed(config.RANDOM_SEED)


# ═════════════════════════════════════════════════════════
#  DIMENSION 1 — LENGTH SCORE
# ═════════════════════════════════════════════════════════
def score_length(question, answer):
    combined = len(question) + len(answer)
    if combined < config.LENGTH_MIN or combined > config.LENGTH_MAX:
        return 0.0
    mid  = (config.LENGTH_MIN + config.LENGTH_MAX) / 2
    half = (config.LENGTH_MAX - config.LENGTH_MIN) / 2
    return round(max(0.0, min(1.0, 1.0 - abs(combined - mid) / half)), 4)


# ═════════════════════════════════════════════════════════
#  DIMENSION 2 — GRAMMAR SCORE
# ═════════════════════════════════════════════════════════
def init_grammar_tool():
    try:
        import language_tool_python
        return language_tool_python.LanguageTool("en-US")
    except Exception as e:
        print(f"  [WARNING] LanguageTool init failed: {e}")
        print(f"  [WARNING] Grammar scores will default to 1.0")
        return None


def score_grammar(text, tool):
    if tool is None:
        return 1.0
    try:
        errors = len(tool.check(text))
        if errors == 0:
            return 1.0
        if errors >= config.GRAMMAR_MAX_ERRORS:
            return 0.0
        return round(1.0 - errors / config.GRAMMAR_MAX_ERRORS, 4)
    except Exception:
        return 1.0


# ═════════════════════════════════════════════════════════
#  DIMENSION 3 — EDUCATIONAL RELEVANCE
# ═════════════════════════════════════════════════════════
def init_embedding_model():
    print("  Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    ref_embs = model.encode(config.REFERENCE_SENTENCES)
    return model, ref_embs


def score_relevance(question, answer, model, ref_embs):
    combined = f"{question} {answer}"
    emb = model.encode([combined])
    sims = cosine_similarity(emb, ref_embs)[0]
    return round(float(np.mean(sims)), 4)


# ═════════════════════════════════════════════════════════
#  DIMENSION 4 — DIVERSITY SCORE
# ═════════════════════════════════════════════════════════
def score_diversity(sample_emb, accepted_embs):
    if len(accepted_embs) == 0:
        return 1.0, False
    window = accepted_embs[-config.DIVERSITY_WINDOW:]
    sims = cosine_similarity(sample_emb.reshape(1, -1), np.array(window))[0]
    max_sim = float(np.max(sims))
    if max_sim > config.DIVERSITY_REJECT_THRESHOLD:
        return 0.0, True
    return round(1.0 - max_sim, 4), False


# ═════════════════════════════════════════════════════════
#  COMPOSITE & FILTER
# ═════════════════════════════════════════════════════════
def composite(l, g, r, d):
    return round(
        config.WEIGHT_LENGTH * l +
        config.WEIGHT_GRAMMAR * g +
        config.WEIGHT_RELEVANCE * r +
        config.WEIGHT_DIVERSITY * d, 4
    )


def run_quality_filtering():
    print("=" * 60)
    print("  STAGE 3: QUALITY FILTERING PIPELINE")
    print("=" * 60)

    print("\n[1/5] Loading raw synthetic data...")
    syn = pd.read_csv(config.SYNTHETIC_RAW_FILE)
    total = len(syn)
    print(f"       Loaded {total} synthetic samples.")

    print("[2/5] Initialising scoring tools...")
    grammar_tool = init_grammar_tool()
    embed_model, ref_embs = init_embedding_model()

    print(f"[3/5] Scoring {total} samples across 4 dimensions...")
    print(f"       Weights: L={config.WEIGHT_LENGTH} G={config.WEIGHT_GRAMMAR} "
          f"R={config.WEIGHT_RELEVANCE} D={config.WEIGHT_DIVERSITY}")
    print(f"       Threshold: composite >= {config.COMPOSITE_THRESHOLD}")

    rows, accepted_embs = [], []
    accepted_n = rejected_n = auto_rejected_n = 0

    for idx, row in syn.iterrows():
        q = str(row["question"])
        a = str(row["answer"])
        txt = f"{q} {a}"

        l_s = score_length(q, a)
        g_s = score_grammar(txt, grammar_tool)
        r_s = score_relevance(q, a, embed_model, ref_embs)
        emb = embed_model.encode([txt])[0]
        d_s, auto_rej = score_diversity(emb, accepted_embs)
        c_s = composite(l_s, g_s, r_s, d_s)

        if auto_rej:
            accepted = False; auto_rejected_n += 1
        elif c_s < config.COMPOSITE_THRESHOLD:
            accepted = False; rejected_n += 1
        else:
            accepted = True; accepted_n += 1
            accepted_embs.append(emb)

        rows.append({
            "question": q, "answer": a, "difficulty": row["difficulty"],
            "length_score": l_s, "grammar_score": g_s,
            "relevance_score": r_s, "diversity_score": d_s,
            "composite_score": c_s, "accepted": accepted,
        })

        if (idx + 1) % 100 == 0 or idx == total - 1:
            print(f"       Scored {idx+1}/{total} | "
                  f"Acc: {accepted_n} | Rej: {rejected_n} | AutoRej: {auto_rejected_n}")

    print("[4/5] Saving scored & filtered datasets...")
    scored_df = pd.DataFrame(rows)
    scored_df.to_csv(config.SYNTHETIC_SCORED_FILE, index=False)

    filtered_df = (scored_df[scored_df["accepted"] == True]
                   .drop(columns=["accepted"])
                   .reset_index(drop=True))
    filtered_df.to_csv(config.SYNTHETIC_FILTERED_FILE, index=False)

    print("[5/5] Computing descriptive statistics...")
    dims = ["length_score", "grammar_score", "relevance_score",
            "diversity_score", "composite_score"]
    stats = scored_df[dims].describe().round(4)
    rate = accepted_n / total * 100

    print(f"\n{'-' * 60}")
    print("  STAGE 3 COMPLETE")
    print(f"{'-' * 60}")
    print(f"  Total synthetic   : {total}")
    print(f"  Accepted          : {accepted_n} ({rate:.1f} %)")
    print(f"  Rejected          : {rejected_n}")
    print(f"  Auto-rejected     : {auto_rejected_n}")
    print(f"\n  Dimension Statistics:")
    print(stats.to_string())
    print(f"\n  Scored  -> {config.SYNTHETIC_SCORED_FILE}")
    print(f"  Filtered -> {config.SYNTHETIC_FILTERED_FILE}")
    print(f"{'-' * 60}\n")

    if grammar_tool:
        try: grammar_tool.close()
        except: pass

    return scored_df, filtered_df


if __name__ == "__main__":
    run_quality_filtering()
