#!/usr/bin/env python3
"""Streamlit demo for Redrob Candidate Ranking System."""

import sys
import os
import streamlit as st
import pandas as pd
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.loader import stream_candidates
from src.jd_parser import parse_jd_from_text as parse_job_description, get_jd_keywords
from src.retrieval import retrieve_candidates, build_candidate_text
from src.semantic_similarity import SemanticSimilarityEngine
from src.feature_engineering import extract_features
from src.scorer import compute_final_score
from src.trap_detection import compute_trap_penalty, detect_honeypot
from src.reasoning import generate_reasoning
from src.ranker import rank_candidates


st.set_page_config(
    page_title="Redrob AI Candidate Ranking",
    page_icon=":robot_face:",
    layout="wide",
)

st.title(":robot_face: Redrob AI Candidate Ranking System")
st.markdown("""
Two-stage pipeline: **BM25 Recall** (100K → 2K) → **Precision Scoring** (2K → Top 100)
""")

# Sidebar
st.sidebar.header("Configuration")
recall_top = st.sidebar.slider("Stage 1 Recall Count", 500, 5000, 2000, 500)
use_semantic = st.sidebar.checkbox("Enable Semantic Similarity", value=True)
use_trap = st.sidebar.checkbox("Enable Trap Detection", value=True)

# Load candidates
@st.cache_data
def load_candidates():
    candidates_path = project_root / "candidates.jsonl"
    if not candidates_path.exists():
        st.error(f"Candidates file not found: {candidates_path}")
        return []
    return list(stream_candidates(str(candidates_path)))


@st.cache_data
def load_jd_text():
    jd_path = project_root / "job_description.docx"
    if not jd_path.exists():
        return ""
    try:
        from docx import Document
        doc = Document(str(jd_path))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    except Exception as e:
        st.warning(f"Could not load JD: {e}")
        return ""


def run_ranking(candidates, jd_text, recall_top, use_semantic, use_trap):
    """Run the two-stage pipeline and return top 100."""
    jd_reqs = parse_job_description(jd_text)
    jd_keywords = get_jd_keywords(jd_reqs)

    # Stage 1: BM25 Recall
    shortlist = retrieve_candidates(candidates, jd_keywords, top_k=recall_top)

    # Semantic Similarity
    sem_scores = {}
    if use_semantic and jd_text:
        sem_engine = SemanticSimilarityEngine()
        sem_engine.initialize(shortlist, jd_text)
        sem_scores = sem_engine.get_scores(shortlist, jd_text)

    # Stage 2: Feature Engineering + Scoring
    scored_list = []
    for cand in shortlist:
        features = extract_features(
            cand,
            jd_keywords=jd_keywords,
            semantic_score=sem_scores.get(cand["candidate_id"], 0.0),
        )
        score = compute_final_score(features)
        scored_list.append({
            "candidate_id": cand["candidate_id"],
            "score": score,
            "features": features,
            "candidate": cand,
        })

    # Rank top 100
    ranked = rank_candidates(scored_list)

    # Generate reasoning
    results = []
    for r in ranked:
        cand = next(s["candidate"] for s in scored_list if s["candidate_id"] == r.candidate_id)
        features = next(s["features"] for s in scored_list if s["candidate_id"] == r.candidate_id)
        reasoning = generate_reasoning(cand, features)
        results.append({
            "rank": r.rank,
            "candidate_id": r.candidate_id,
            "score": r.score,
            "reasoning": reasoning,
            "title": cand["profile"].get("current_title", "N/A"),
            "company": cand["profile"].get("current_company", "N/A"),
            "yoe": cand["profile"].get("years_of_experience", 0),
            "location": cand["profile"].get("location", "N/A"),
            "open_to_work": cand["redrob_signals"].get("open_to_work_flag", False),
            "response_rate": cand["redrob_signals"].get("recruiter_response_rate", 0),
            "trap_penalty": features.get("trap_penalty", 0),
        })

    return results, jd_reqs


# Main content
candidates = load_candidates()
jd_text = load_jd_text()

if not candidates:
    st.error("No candidates loaded. Check that candidates.jsonl exists.")
    st.stop()

st.success(f"Loaded {len(candidates):,} candidates")

if jd_text:
    jd_reqs = parse_job_description(jd_text)
    st.info(f"**JD Parsed**: {len(jd_reqs.required_skills)} required skills, "
            f"{len(jd_reqs.preferred_skills)} preferred, "
            f"Experience: {jd_reqs.experience_range}")

# Run button
if st.button(":rocket: Run Ranking Pipeline", type="primary"):
    with st.spinner("Running two-stage pipeline..."):
        results, jd_reqs = run_ranking(candidates, jd_text, recall_top, use_semantic, use_trap)

    st.success(f"Ranking complete! Top 100 candidates identified.")

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Top Score", f"{results[0]['score']:.4f}")
    col2.metric("Bottom Score", f"{results[-1]['score']:.4f}")
    col3.metric("Avg Score", f"{sum(r['score'] for r in results) / len(results):.4f}")
    col4.metric("Open to Work", sum(1 for r in results if r['open_to_work']))

    # Results table
    st.subheader("Top 100 Candidates")
    df = pd.DataFrame(results)
    st.dataframe(
        df[["rank", "candidate_id", "score", "title", "company", "yoe", "location",
            "open_to_work", "response_rate", "trap_penalty", "reasoning"]],
        use_container_width=True,
        height=600,
    )

    # Candidate detail
    st.subheader("Candidate Detail")
    selected_id = st.selectbox("Select a candidate:", [r["candidate_id"] for r in results])
    selected = next(r for r in results if r["candidate_id"] == selected_id)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**{selected['title']}** at {selected['company']}")
        st.markdown(f"Location: {selected['location']}")
        st.markdown(f"YoE: {selected['yoe']}")
        st.markdown(f"Open to Work: {'Yes' if selected['open_to_work'] else 'No'}")
        st.markdown(f"Response Rate: {selected['response_rate']:.0%}")
    with col_b:
        st.markdown(f"**Score: {selected['score']:.4f}**")
        st.markdown(f"Trap Penalty: {selected['trap_penalty']:.3f}")
        st.markdown(f"**Reasoning:** {selected['reasoning']}")

    # Download
    csv_data = pd.DataFrame(results).to_csv(index=False)
    st.download_button(
        label="Download Top 100 as CSV",
        data=csv_data,
        file_name="ranking_results.csv",
        mime="text/csv",
    )
