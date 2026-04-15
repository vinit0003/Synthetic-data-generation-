import sys, os
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import time
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import config

# ─── Page Configuration ─────────────────────────────────────
st.set_page_config(
    page_title="Educational NLP Data Studio",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS for Premium Look ────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    * { font-family: 'Inter', sans-serif; }

    .main { background-color: #0e1117; }

    .metric-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #252b3b 100%);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        transition: transform 0.3s ease;
    }
    .metric-card:hover { transform: translateY(-4px); }
    .metric-value {
        font-size: 2.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #7c3aed, #06b6d4);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 4px;
    }

    .score-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .score-high { background: rgba(16,185,129,0.15); color: #10b981; }
    .score-mid  { background: rgba(245,158,11,0.15); color: #f59e0b; }
    .score-low  { background: rgba(239,68,68,0.15);  color: #ef4444; }

    .diff-easy   { background: #10b981; color: white; padding: 3px 10px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }
    .diff-medium { background: #f59e0b; color: white; padding: 3px 10px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }
    .diff-hard   { background: #ef4444; color: white; padding: 3px 10px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e1b4b 100%);
    }
    div[data-testid="stSidebar"] h1,
    div[data-testid="stSidebar"] h2,
    div[data-testid="stSidebar"] label { color: #e2e8f0 !important; }

    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: rgba(255,255,255,0.05);
        border-radius: 8px;
        padding: 8px 20px;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        background-color: #7c3aed !important;
        color: white !important;
    }

    .header-gradient {
        background: linear-gradient(135deg, #7c3aed 0%, #06b6d4 50%, #10b981 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.2rem;
        font-weight: 700;
    }
</style>
""", unsafe_allow_html=True)


# ─── Lazy-load heavy models ─────────────────────────────────
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model():
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    ref_embs = model.encode(config.REFERENCE_SENTENCES)
    return model, ref_embs, cos_sim


@st.cache_resource(show_spinner="Loading Gemini model...")
def load_gemini():
    try:
        import google.generativeai as genai
        genai.configure(api_key=config.GEMINI_API_KEY)
        model = genai.GenerativeModel(config.GEMINI_MODEL)
        # Quick test
        model.generate_content("Say hi")
        return model, True
    except Exception as e:
        return None, False


# ─── Core Functions ──────────────────────────────────────────
def generate_qa_gemini(topic, num_pairs, model):
    """Generate Q&A pairs via Gemini API."""
    prompt = f"""You are an expert educational content creator designing Q&A materials for training AI tutors and educational chatbots.

Generate exactly {num_pairs} question-answer pairs about the topic: "{topic}"

These should be suitable for educational purposes — testing comprehension, analysis, and critical thinking.

RULES:
- Each Q&A must be educationally relevant and pedagogically sound
- Include a difficulty label: easy, medium, or hard
- Answers should be 1-3 sentences, clear and instructive
- Return ONLY a valid JSON array

OUTPUT FORMAT:
[
  {{"question": "...", "answer": "...", "difficulty": "easy|medium|hard"}},
  ...
]"""

    try:
        response = model.generate_content(prompt)
        raw = response.text.strip()
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:-1])
        return json.loads(raw), None
    except Exception as e:
        return None, str(e)


def generate_qa_simulation(topic, num_pairs):
    """Fallback: template-based generation."""
    templates = [
        ("What is {topic}?", "This refers to a key concept in education that involves understanding and applying knowledge about {topic}."),
        ("Why is {topic} important in education?", "{topic} is important because it helps students build critical thinking skills and deepens their understanding of the subject matter."),
        ("Explain the main principles of {topic}.", "The core principles of {topic} include systematic analysis, evidence-based reasoning, and practical application of theoretical knowledge."),
        ("How does {topic} relate to modern learning?", "{topic} connects to modern pedagogical approaches by emphasising active engagement and deeper comprehension of complex ideas."),
        ("What are the challenges of teaching {topic}?", "Teaching {topic} presents challenges such as varying student backgrounds, abstract concepts that require concrete examples, and the need for interactive materials."),
        ("Compare different approaches to {topic}.", "Different approaches to {topic} include traditional lecture-based methods, inquiry-based learning, and technology-enhanced instruction, each with distinct advantages."),
        ("How can AI tutors help students learn {topic}?", "AI tutors can help with {topic} by providing personalised feedback, adaptive difficulty levels, and instant explanations tailored to individual learning styles."),
        ("What prerequisites are needed for {topic}?", "Prerequisites for studying {topic} typically include foundational knowledge in related subjects, basic analytical skills, and familiarity with key terminology."),
        ("Describe a real-world application of {topic}.", "A real-world application of {topic} can be found in educational technology, where it informs the design of adaptive learning systems and automated assessment tools."),
        ("What is the future of {topic} in education?", "The future of {topic} in education involves greater integration with artificial intelligence, personalised learning pathways, and data-driven instructional strategies."),
        ("How do you assess understanding of {topic}?", "Understanding of {topic} can be assessed through formative quizzes, project-based evaluations, and reflective discussion exercises."),
        ("What common misconceptions exist about {topic}?", "Common misconceptions about {topic} include oversimplification of core concepts and confusion between related but distinct principles."),
    ]

    diffs = ["easy", "medium", "hard"]
    results = []
    for i in range(num_pairs):
        q_t, a_t = templates[i % len(templates)]
        results.append({
            "question": q_t.format(topic=topic),
            "answer": a_t.format(topic=topic),
            "difficulty": diffs[i % 3],
        })
    return results


def score_qa_pair(question, answer, embed_model, ref_embs, cos_sim, accepted_embs):
    """Score a single Q&A pair across 4 dimensions."""
    combined = f"{question} {answer}"

    # Dim 1: Length
    clen = len(question) + len(answer)
    if clen < config.LENGTH_MIN or clen > config.LENGTH_MAX:
        length_s = 0.0
    else:
        mid = (config.LENGTH_MIN + config.LENGTH_MAX) / 2
        half = (config.LENGTH_MAX - config.LENGTH_MIN) / 2
        length_s = round(max(0.0, min(1.0, 1.0 - abs(clen - mid) / half)), 4)

    # Dim 2: Grammar (simplified — no LanguageTool in dashboard for speed)
    grammar_s = 1.0

    # Dim 3: Relevance
    emb = embed_model.encode([combined])
    sims = cos_sim(emb, ref_embs)[0]
    relevance_s = round(float(np.mean(sims)), 4)

    # Dim 4: Diversity
    sample_emb = emb[0]
    if len(accepted_embs) == 0:
        diversity_s = 1.0
        auto_rej = False
    else:
        window = accepted_embs[-config.DIVERSITY_WINDOW:]
        d_sims = cos_sim(sample_emb.reshape(1, -1), np.array(window))[0]
        max_sim = float(np.max(d_sims))
        if max_sim > config.DIVERSITY_REJECT_THRESHOLD:
            diversity_s = 0.0
            auto_rej = True
        else:
            diversity_s = round(1.0 - max_sim, 4)
            auto_rej = False

    # Composite
    composite_s = round(
        config.WEIGHT_LENGTH * length_s +
        config.WEIGHT_GRAMMAR * grammar_s +
        config.WEIGHT_RELEVANCE * relevance_s +
        config.WEIGHT_DIVERSITY * diversity_s, 4
    )

    accepted = (not auto_rej) and (composite_s >= config.COMPOSITE_THRESHOLD)

    return {
        "length_score": length_s,
        "grammar_score": grammar_s,
        "relevance_score": relevance_s,
        "diversity_score": diversity_s,
        "composite_score": composite_s,
        "accepted": accepted,
        "embedding": sample_emb,
    }


def score_badge(val):
    if val >= 0.7:
        return f'<span class="score-badge score-high">{val:.3f}</span>'
    elif val >= 0.4:
        return f'<span class="score-badge score-mid">{val:.3f}</span>'
    else:
        return f'<span class="score-badge score-low">{val:.3f}</span>'


def diff_badge(d):
    return f'<span class="diff-{d}">{d.upper()}</span>'


# ─── Sidebar ─────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎓 Data Studio")
    st.markdown("**Synthetic Data Generation** for Educational NLP")
    st.divider()

    topic = st.text_input("📝 Enter a topic", placeholder="e.g. Machine Learning, Photosynthesis...")
    num_pairs = st.slider("Number of Q&A pairs", min_value=3, max_value=15, value=6)

    st.divider()
    st.markdown("### ⚙️ Quality Filter Weights")
    w_len = st.slider("Length", 0.0, 1.0, config.WEIGHT_LENGTH, 0.05)
    w_gram = st.slider("Grammar", 0.0, 1.0, config.WEIGHT_GRAMMAR, 0.05)
    w_rel = st.slider("Relevance", 0.0, 1.0, config.WEIGHT_RELEVANCE, 0.05)
    w_div = st.slider("Diversity", 0.0, 1.0, config.WEIGHT_DIVERSITY, 0.05)
    threshold = st.slider("Accept threshold", 0.0, 1.0, config.COMPOSITE_THRESHOLD, 0.05)

    generate_btn = st.button("🚀 Generate & Score", type="primary", use_container_width=True)

    st.divider()
    st.markdown("### 📊 Pipeline Data")
    if st.button("Load existing results", use_container_width=True):
        st.session_state["show_pipeline"] = True

    st.divider()
    st.caption("Powered by SQuAD v2 + Gemini API")


# ─── Main Content ───────────────────────────────────────────
st.markdown('<p class="header-gradient">Educational NLP Data Studio</p>', unsafe_allow_html=True)
st.markdown("Generate synthetic Q&A data, score it through a 4-dimension quality filter, and explore the results — all in real time.")

tab1, tab2, tab3 = st.tabs(["🔬 Live Generator", "📊 Pipeline Analytics", "📁 Data Explorer"])

# ═══════════════════════════════════════════════════════════
#  TAB 1: LIVE GENERATOR
# ═══════════════════════════════════════════════════════════
with tab1:
    if generate_btn and topic:
        embed_model, ref_embs, cos_sim = load_embedding_model()
        gemini_model, gemini_ok = load_gemini()

        # 1) Generate
        with st.status("Generating Q&A pairs...", expanded=True) as status:
            st.write(f"Topic: **{topic}** | Pairs: **{num_pairs}**")

            if gemini_ok:
                st.write("🟢 Using **Gemini API** (live generation)")
                qa_pairs, err = generate_qa_gemini(topic, num_pairs, gemini_model)
                if err:
                    st.warning(f"API error: {err[:100]}. Falling back to simulation.")
                    qa_pairs = generate_qa_simulation(topic, num_pairs)
            else:
                st.write("🟡 Using **Simulation Mode** (API unavailable)")
                qa_pairs = generate_qa_simulation(topic, num_pairs)

            st.write(f"✅ Generated **{len(qa_pairs)}** Q&A pairs")
            status.update(label="Generation complete!", state="complete")

        # 2) Score
        with st.status("Running quality filter...", expanded=True) as status:
            scored = []
            accepted_embs = []
            progress = st.progress(0)

            for i, pair in enumerate(qa_pairs):
                result = score_qa_pair(
                    pair["question"], pair["answer"],
                    embed_model, ref_embs, cos_sim, accepted_embs
                )
                if result["accepted"]:
                    accepted_embs.append(result["embedding"])

                scored.append({
                    "question": pair["question"],
                    "answer": pair["answer"],
                    "difficulty": pair["difficulty"],
                    **{k: v for k, v in result.items() if k != "embedding"},
                })
                progress.progress((i + 1) / len(qa_pairs))

            status.update(label="Scoring complete!", state="complete")

        # Store in session
        st.session_state["scored_data"] = scored

        # 3) Show metrics
        df = pd.DataFrame(scored)
        accepted_count = df["accepted"].sum()
        total = len(df)

        st.markdown("### 📈 Results Overview")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{total}</div>
                <div class="metric-label">Generated</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{accepted_count}</div>
                <div class="metric-label">Accepted</div>
            </div>""", unsafe_allow_html=True)
        with c3:
            rate = accepted_count / total * 100 if total > 0 else 0
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{rate:.0f}%</div>
                <div class="metric-label">Acceptance Rate</div>
            </div>""", unsafe_allow_html=True)
        with c4:
            st.markdown(f"""<div class="metric-card">
                <div class="metric-value">{df['composite_score'].mean():.3f}</div>
                <div class="metric-label">Mean Composite</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")

        # 4) Score distribution radar/bar
        col_chart, col_table = st.columns([1, 1])
        with col_chart:
            dims = ["length_score", "grammar_score", "relevance_score", "diversity_score"]
            means = [df[d].mean() for d in dims]
            labels = ["Length", "Grammar", "Relevance", "Diversity"]

            fig = go.Figure(go.Scatterpolar(
                r=means + [means[0]],
                theta=labels + [labels[0]],
                fill="toself",
                fillcolor="rgba(124,58,237,0.2)",
                line=dict(color="#7c3aed", width=2),
                marker=dict(size=8),
            ))
            fig.update_layout(
                polar=dict(
                    bgcolor="rgba(0,0,0,0)",
                    radialaxis=dict(range=[0, 1], gridcolor="rgba(255,255,255,0.1)"),
                    angularaxis=dict(gridcolor="rgba(255,255,255,0.1)"),
                ),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
                title="Quality Dimension Averages",
                height=400,
                margin=dict(t=60, b=20),
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_table:
            fig2 = go.Figure()
            colors = {"accepted": "#10b981", "rejected": "#ef4444"}
            for status_val, color in [("Accepted", "#10b981"), ("Rejected", "#ef4444")]:
                mask = df["accepted"] == (status_val == "Accepted")
                sub = df[mask]
                if len(sub) > 0:
                    fig2.add_trace(go.Bar(
                        x=sub.index,
                        y=sub["composite_score"],
                        name=status_val,
                        marker_color=color,
                        opacity=0.85,
                    ))
            fig2.add_hline(y=threshold, line_dash="dash", line_color="#f59e0b",
                          annotation_text=f"Threshold: {threshold}")
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"),
                title="Composite Scores by Sample",
                xaxis_title="Sample #", yaxis_title="Composite Score",
                yaxis=dict(range=[0, 1], gridcolor="rgba(255,255,255,0.08)"),
                xaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
                height=400,
                margin=dict(t=60, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig2, use_container_width=True)

        # 5) Detailed Q&A cards
        st.markdown("### 📝 Generated Q&A Pairs")
        for i, row in enumerate(scored):
            status_icon = "✅" if row["accepted"] else "❌"
            with st.expander(f"{status_icon} Q{i+1}: {row['question'][:80]}...", expanded=i < 3):
                qcol, acol = st.columns([1, 1])
                with qcol:
                    st.markdown(f"**Question:** {row['question']}")
                with acol:
                    st.markdown(f"**Answer:** {row['answer']}")

                st.markdown(
                    f"**Difficulty:** {diff_badge(row['difficulty'])} &nbsp;&nbsp; "
                    f"**Length:** {score_badge(row['length_score'])} &nbsp;&nbsp; "
                    f"**Grammar:** {score_badge(row['grammar_score'])} &nbsp;&nbsp; "
                    f"**Relevance:** {score_badge(row['relevance_score'])} &nbsp;&nbsp; "
                    f"**Diversity:** {score_badge(row['diversity_score'])} &nbsp;&nbsp; "
                    f"**Composite:** {score_badge(row['composite_score'])}",
                    unsafe_allow_html=True,
                )

        # 6) Export
        st.markdown("### 💾 Export")
        export_df = pd.DataFrame([{k: v for k, v in r.items() if k != "embedding"} for r in scored])
        c1, c2 = st.columns(2)
        with c1:
            csv = export_df.to_csv(index=False)
            st.download_button("📥 Download CSV", csv, f"synthetic_{topic.replace(' ', '_')}.csv", "text/csv", use_container_width=True)
        with c2:
            jsonl = "\n".join([json.dumps(r) for r in export_df.to_dict(orient="records")])
            st.download_button("📥 Download JSONL", jsonl, f"synthetic_{topic.replace(' ', '_')}.jsonl", "text/plain", use_container_width=True)

    elif generate_btn and not topic:
        st.warning("Please enter a topic in the sidebar first.")
    else:
        st.info("👈 Enter a topic in the sidebar and click **Generate & Score** to get started.")


# ═══════════════════════════════════════════════════════════
#  TAB 2: PIPELINE ANALYTICS
# ═══════════════════════════════════════════════════════════
with tab2:
    eval_path = config.EVALUATION_RESULTS_FILE
    scored_path = config.SYNTHETIC_SCORED_FILE

    if os.path.exists(eval_path) and os.path.exists(scored_path):
        with open(eval_path) as f:
            eval_data = json.load(f)

        scored_df = pd.read_csv(scored_path)

        st.markdown("### 🏆 Downstream Evaluation — 3-Condition Comparison")
        conditions = eval_data["conditions"]
        fig_eval = go.Figure()
        names = [c["name"] for c in conditions]
        fig_eval.add_trace(go.Bar(name="Accuracy", x=names, y=[c["accuracy"] for c in conditions],
                                  marker_color="#06b6d4", text=[f"{c['accuracy']:.3f}" for c in conditions], textposition="outside"))
        fig_eval.add_trace(go.Bar(name="F1 (Macro)", x=names, y=[c["f1_macro"] for c in conditions],
                                  marker_color="#7c3aed", text=[f"{c['f1_macro']:.3f}" for c in conditions], textposition="outside"))
        fig_eval.update_layout(barmode="group", yaxis=dict(range=[0, 1], gridcolor="rgba(255,255,255,0.08)"),
                               paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font=dict(color="white"), height=450, margin=dict(t=40))
        st.plotly_chart(fig_eval, use_container_width=True)

        imp = eval_data.get("improvements", {})
        ic1, ic2 = st.columns(2)
        with ic1:
            val = imp.get("filtered_vs_baseline_pct_points", 0)
            st.metric("Filtered vs Baseline (F1)", f"{val:+.2f} pp")
        with ic2:
            val = imp.get("filtered_vs_unfiltered_pct_points", 0)
            st.metric("Filtered vs Unfiltered (F1)", f"{val:+.2f} pp")

        st.divider()
        st.markdown("### 📊 Quality Score Distributions")

        dims_info = [
            ("length_score", "Length", "#4CAF50"),
            ("grammar_score", "Grammar", "#2196F3"),
            ("relevance_score", "Relevance", "#9C27B0"),
            ("diversity_score", "Diversity", "#FF5722"),
        ]

        fig_dims = make_subplots(rows=2, cols=2, subplot_titles=[d[1] for d in dims_info])
        for i, (col, title, color) in enumerate(dims_info):
            r, c = divmod(i, 2)
            fig_dims.add_trace(
                go.Histogram(x=scored_df[col], nbinsx=25, marker_color=color, opacity=0.75, name=title),
                row=r+1, col=c+1,
            )
        fig_dims.update_layout(
            showlegend=False, height=500,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"), margin=dict(t=60),
        )
        fig_dims.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
        fig_dims.update_yaxes(gridcolor="rgba(255,255,255,0.05)")
        st.plotly_chart(fig_dims, use_container_width=True)

        st.divider()
        st.markdown("### 📈 Acceptance Curve")
        thresholds = np.arange(0.0, 1.01, 0.02)
        scores = scored_df["composite_score"].values
        rates = [(scores >= t).sum() / len(scores) * 100 for t in thresholds]

        fig_ac = go.Figure()
        fig_ac.add_trace(go.Scatter(x=thresholds, y=rates, mode="lines",
                                    line=dict(color="#E91E63", width=3), name="Acceptance Rate"))
        fig_ac.add_vline(x=config.COMPOSITE_THRESHOLD, line_dash="dash", line_color="yellow",
                         annotation_text=f"Threshold: {config.COMPOSITE_THRESHOLD}")
        fig_ac.update_layout(
            xaxis_title="Threshold", yaxis_title="Acceptance Rate (%)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"), height=400,
            xaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
            yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
        )
        st.plotly_chart(fig_ac, use_container_width=True)
    else:
        st.info("Run `python main.py` first to generate pipeline data, then come back here to explore it.")


# ═══════════════════════════════════════════════════════════
#  TAB 3: DATA EXPLORER
# ═══════════════════════════════════════════════════════════
with tab3:
    st.markdown("### 📁 Browse Generated Datasets")

    files = {
        "Seed Data": config.SEED_DATA_FILE,
        "Training Data": config.TRAIN_DATA_FILE,
        "Test Data": config.TEST_DATA_FILE,
        "Synthetic Raw": config.SYNTHETIC_RAW_FILE,
        "Synthetic Scored": config.SYNTHETIC_SCORED_FILE,
        "Synthetic Filtered": config.SYNTHETIC_FILTERED_FILE,
    }

    selected = st.selectbox("Choose dataset", list(files.keys()))
    path = files[selected]

    if os.path.exists(path):
        df = pd.read_csv(path)

        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            st.metric("Rows", len(df))
        with mc2:
            st.metric("Columns", len(df.columns))
        with mc3:
            size_kb = os.path.getsize(path) / 1024
            st.metric("Size", f"{size_kb:.1f} KB")

        # Search filter
        search = st.text_input("🔍 Search in questions...", "")
        if search:
            df = df[df["question"].str.contains(search, case=False, na=False)]
            st.caption(f"Showing {len(df)} matching rows")

        st.dataframe(df, use_container_width=True, height=500)

        csv = df.to_csv(index=False)
        st.download_button(f"📥 Download {selected}", csv, f"{selected.lower().replace(' ', '_')}.csv",
                          "text/csv", use_container_width=True)
    else:
        st.warning(f"File not found: `{path}`. Run the pipeline first.")
