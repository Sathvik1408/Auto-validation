#!/usr/bin/env python3
"""Ablation study: compare different pipeline configurations."""

import sys
import os
import time
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.loader import stream_candidates
from src.jd_parser import parse_jd_from_text as parse_job_description, get_jd_keywords
from src.retrieval import retrieve_candidates, build_jd_text
from src.semantic_similarity import SemanticSimilarityEngine
from src.feature_engineering import extract_features
from src.scorer import compute_final_score
from src.trap_detection import compute_trap_penalty
from src.ranker import rank_candidates


def load_candidates(filepath):
    return list(stream_candidates(filepath))


def load_jd(jd_path):
    from docx import Document
    doc = Document(jd_path)
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    return parse_job_description(text)


def run_ablation(candidates, jd_reqs, jd_text, jd_keywords):
    """Run different configurations and collect metrics."""
    results = {}
    top_100_ids = {}

    # === Config 1: Baseline (no semantic, no trap, no JD keywords) ===
    print("\n[1/6] Baseline: skill + exp + role + signal only", flush=True)
    shortlist_1 = retrieve_candidates(candidates, jd_keywords, top_k=2000)
    scored_1 = []
    for cand in shortlist_1:
        features = extract_features(cand)
        score = compute_final_score(features)
        scored_1.append({"candidate_id": cand["candidate_id"], "score": score, "features": features, "candidate": cand})
    ranked_1 = rank_candidates(scored_1)
    top_100_ids["baseline"] = [r.candidate_id for r in ranked_1]
    results["baseline"] = {
        "score_range": (ranked_1[-1].score, ranked_1[0].score),
        "avg_score": sum(r.score for r in ranked_1) / len(ranked_1),
        "top_5": [(r.candidate_id, r.score) for r in ranked_1[:5]],
    }

    # === Config 2: + Trap Detection ===
    print("[2/6] + Trap Detection", flush=True)
    scored_2 = []
    for cand in shortlist_1:
        features = extract_features(cand)
        score = compute_final_score(features)
        scored_2.append({"candidate_id": cand["candidate_id"], "score": score, "features": features, "candidate": cand})
    ranked_2 = rank_candidates(scored_2)
    top_100_ids["with_trap"] = [r.candidate_id for r in ranked_2]
    results["with_trap"] = {
        "score_range": (ranked_2[-1].score, ranked_2[0].score),
        "avg_score": sum(r.score for r in ranked_2) / len(ranked_2),
        "top_5": [(r.candidate_id, r.score) for r in ranked_2[:5]],
    }

    # === Config 3: + JD Keywords (skill_score boost) ===
    print("[3/6] + JD Keywords", flush=True)
    scored_3 = []
    for cand in shortlist_1:
        features = extract_features(cand, jd_keywords=jd_keywords)
        score = compute_final_score(features)
        scored_3.append({"candidate_id": cand["candidate_id"], "score": score, "features": features, "candidate": cand})
    ranked_3 = rank_candidates(scored_3)
    top_100_ids["with_jd_keywords"] = [r.candidate_id for r in ranked_3]
    results["with_jd_keywords"] = {
        "score_range": (ranked_3[-1].score, ranked_3[0].score),
        "avg_score": sum(r.score for r in ranked_3) / len(ranked_3),
        "top_5": [(r.candidate_id, r.score) for r in ranked_3[:5]],
    }

    # === Config 4: + Semantic Similarity (TF-IDF) ===
    print("[4/6] + Semantic Similarity (TF-IDF)", flush=True)
    sem_engine = SemanticSimilarityEngine()
    sem_engine.initialize(shortlist_1, jd_text)
    sem_scores = sem_engine.get_scores(shortlist_1, jd_text)
    scored_4 = []
    for cand in shortlist_1:
        features = extract_features(
            cand, jd_keywords=jd_keywords,
            semantic_score=sem_scores.get(cand["candidate_id"], 0.0),
        )
        score = compute_final_score(features)
        scored_4.append({"candidate_id": cand["candidate_id"], "score": score, "features": features, "candidate": cand})
    ranked_4 = rank_candidates(scored_4)
    top_100_ids["with_semantic"] = [r.candidate_id for r in ranked_4]
    results["with_semantic"] = {
        "score_range": (ranked_4[-1].score, ranked_4[0].score),
        "avg_score": sum(r.score for r in ranked_4) / len(ranked_4),
        "top_5": [(r.candidate_id, r.score) for r in ranked_4[:5]],
    }

    # === Config 5: Full (all features, no LTR) ===
    print("[5/6] Full (all features, no LTR)", flush=True)
    top_100_ids["full"] = [r.candidate_id for r in ranked_4]
    results["full"] = results["with_semantic"]

    # === Config 6: Semantic with sentence-transformers (if available) ===
    print("[6/6] Checking sentence-transformers availability...", flush=True)
    try:
        from sentence_transformers import SentenceTransformer
        st_engine = SemanticSimilarityEngine()
        st_engine._model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        st_engine.backend = "sentence-transformers"
        st_scores = st_engine.get_scores(shortlist_1, jd_text)
        scored_6 = []
        for cand in shortlist_1:
            features = extract_features(
                cand, jd_keywords=jd_keywords,
                semantic_score=st_scores.get(cand["candidate_id"], 0.0),
            )
            score = compute_final_score(features)
            scored_6.append({"candidate_id": cand["candidate_id"], "score": score, "features": features, "candidate": cand})
        ranked_6 = rank_candidates(scored_6)
        results["with_sentence_transformers"] = {
            "score_range": (ranked_6[-1].score, ranked_6[0].score),
            "avg_score": sum(r.score for r in ranked_6) / len(ranked_6),
            "top_5": [(r.candidate_id, r.score) for r in ranked_6[:5]],
        }
        print("  sentence-transformers available!", flush=True)
    except Exception as e:
        print(f"  sentence-transformers not available: {e}", flush=True)
        results["with_sentence_transformers"] = {"note": "not available"}

    # Compute overlap between configurations
    overlap = {}
    configs = list(top_100_ids.keys())
    for i, c1 in enumerate(configs):
        for c2 in configs[i+1:]:
            set1 = set(top_100_ids[c1])
            set2 = set(top_100_ids[c2])
            overlap[f"{c1}_vs_{c2}"] = len(set1 & set2)

    results["overlap"] = overlap

    return results


def main():
    base = Path(__file__).parent.parent
    candidates_path = base / "candidates.jsonl"
    jd_path = base / "job_description.docx"

    print("Loading candidates...", flush=True)
    candidates = load_candidates(str(candidates_path))
    print(f"  Loaded {len(candidates)} candidates", flush=True)

    print("Loading JD...", flush=True)
    jd_reqs = load_jd(str(jd_path))
    jd_keywords = get_jd_keywords(jd_reqs)
    jd_text = "\n".join([p.text for p in __import__("docx").Document(str(jd_path)).paragraphs if p.text.strip()])

    t0 = time.time()
    results = run_ablation(candidates, jd_reqs, jd_text, jd_keywords)
    elapsed = time.time() - t0

    # Write results
    output_path = base / "outputs" / "ablation_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nAblation results written to {output_path}")

    # Print summary
    print(f"\n{'='*70}")
    print("ABLATION STUDY RESULTS")
    print(f"{'='*70}")
    print(f"{'Config':<30} {'Avg Score':>10} {'Min':>8} {'Max':>8}")
    print(f"{'-'*70}")
    for config, data in results.items():
        if config == "overlap" or "note" in data:
            continue
        avg = data.get("avg_score", 0)
        rng = data.get("score_range", (0, 0))
        print(f"{config:<30} {avg:>10.4f} {rng[0]:>8.4f} {rng[1]:>8.4f}")

    print(f"\n{'='*70}")
    print("TOP-100 OVERLAP (intersection size)")
    print(f"{'='*70}")
    for pair, count in results.get("overlap", {}).items():
        print(f"  {pair}: {count}/100")

    print(f"\nTotal ablation time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
