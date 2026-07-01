#!/usr/bin/env python3
"""CLI entry point: two-stage candidate ranking pipeline with profiling."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.loader import stream_candidates
from src.jd_parser import parse_jd_from_text as parse_job_description
from src.retrieval import retrieve_candidates, build_jd_text
from src.semantic_similarity import SemanticSimilarityEngine
from src.feature_engineering import extract_features
from src.scorer import compute_final_score
from src.reasoning import generate_reasoning_batch
from src.ranker import rank_candidates, verify_monotonic, ScoredCandidate
from src.submit import write_submission, run_validation
from src.profiler import Profiler


def main():
    parser = argparse.ArgumentParser(description="Redrob Two-Stage Candidate Ranking System")
    parser.add_argument("--input", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--jd", default=None, help="Path to job_description.docx or .txt (optional)")
    parser.add_argument("--recall-top", type=int, default=2000, help="Stage 1 BM25 recall count (default: 2000)")
    parser.add_argument("--no-ltr", action="store_true", help="Disable learning-to-rank (use weighted scoring only)")
    args = parser.parse_args()

    profiler = Profiler()
    t_total = time.time()

    # --- Stage 0: Load candidates ---
    profiler.start("load_candidates")
    candidates = []
    for i, cand in enumerate(stream_candidates(args.input)):
        candidates.append(cand)
        if (i + 1) % 20000 == 0:
            print(f"  Loaded {i + 1} candidates...", file=sys.stderr)
    print(f"  Total valid candidates: {len(candidates)}", file=sys.stderr)
    profiler.stop()

    # --- Stage 0b: Parse JD ---
    profiler.start("parse_jd")
    jd_text = ""
    jd_path = args.jd
    if jd_path is None:
        # Try common locations relative to this script's parent
        project_root = Path(__file__).parent.parent
        for p in [project_root / "job_description.docx", project_root / "data" / "job_description.docx",
                  project_root / "job_description.txt", project_root / "data" / "job_description.txt",
                  Path("job_description.docx"), Path("data/job_description.docx"),
                  Path("job_description.txt"), Path("data/job_description.txt")]:
            if p.exists():
                jd_path = str(p)
                break
    if jd_path and Path(jd_path).exists():
        ext = Path(jd_path).suffix.lower()
        if ext == ".docx":
            try:
                from docx import Document as DocxDocument
                doc = DocxDocument(jd_path)
                jd_text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
            except ImportError:
                print("  WARNING: python-docx not installed, cannot read .docx JD", file=sys.stderr)
        elif ext == ".txt":
            jd_text = Path(jd_path).read_text(encoding="utf-8")
    jd_reqs = parse_job_description(jd_text)
    print(f"  JD parsed: {len(jd_reqs.required_skills)} required skills, {len(jd_reqs.preferred_skills)} preferred", file=sys.stderr)
    profiler.stop()

    # Build JD keywords dict for retrieval and scoring
    jd_keywords = {
        "required": set(jd_reqs.required_skills),
        "preferred": set(jd_reqs.preferred_skills),
        "all_wanted": set(jd_reqs.required_skills) | set(jd_reqs.preferred_skills),
        "experience_range": jd_reqs.experience_range,
    }

    # --- Stage 1: BM25 Recall ---
    profiler.start("stage1_bm25_recall")
    shortlist = retrieve_candidates(candidates, jd_keywords, top_k=args.recall_top)
    shortlist_ids = {c["candidate_id"] for c in shortlist}
    print(f"  Stage 1 recall: {len(shortlist)} candidates from {len(candidates)} total", file=sys.stderr)
    profiler.stop()

    # --- Semantic Similarity on shortlist ---
    profiler.start("semantic_similarity")
    sem_engine = SemanticSimilarityEngine()
    sem_engine.initialize(shortlist, jd_text)
    sem_scores = sem_engine.get_scores(shortlist, jd_text)
    print(f"  Semantic scores computed for {len(shortlist)} candidates (method: {sem_engine.backend})", file=sys.stderr)
    profiler.stop()

    # --- Stage 2: Feature engineering on shortlist ---
    profiler.start("stage2_feature_engineering")
    scored_list = []
    for i, cand in enumerate(shortlist):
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
        if (i + 1) % 500 == 0:
            print(f"  Stage 2 scored {i + 1}/{len(shortlist)}...", file=sys.stderr)
    profiler.stop()

    # --- LTR model (optional) ---
    if not args.no_ltr:
        profiler.start("ltr_model")
        try:
            from src.ltr_model import LTRModel
            ltr = LTRModel(backend="lightgbm")
            ltr.fit(shortlist, [s["features"] for s in scored_list], jd_keywords)
            if ltr.is_fitted:
                ltr_preds = ltr.predict(shortlist, [s["features"] for s in scored_list])
                for i, s in enumerate(scored_list):
                    ltr_score = ltr_preds[i] if i < len(ltr_preds) else 0.0
                    s["score"] = compute_final_score(s["features"], use_ltr=True, ltr_score=ltr_score)
                print(f"  LTR applied ({ltr.backend}), combined with heuristic scoring", file=sys.stderr)
            else:
                print(f"  LTR: not enough training data, using heuristic scores only", file=sys.stderr)
        except Exception as e:
            print(f"  LTR failed ({e}), using heuristic scores only", file=sys.stderr)
        profiler.stop()

    # --- Rank top 100 ---
    profiler.start("ranking")
    # Also include candidates from full 100K that scored well in features but not in shortlist
    # For now, just rank the shortlist (Stage 2 results)
    for s in scored_list:
        s["rounded_score"] = round(s["score"], 4)
    sorted_scored = sorted(scored_list, key=lambda x: (-x["rounded_score"], x["candidate_id"]))
    top_100_inputs = sorted_scored[:100]
    profiler.stop()

    # --- Reasoning ---
    profiler.start("reasoning")
    reasoning_list = generate_reasoning_batch(
        [s["candidate"] for s in top_100_inputs],
        [s["features"] for s in top_100_inputs],
    )
    results = []
    for rank_idx, (s, reasoning) in enumerate(zip(top_100_inputs, reasoning_list), 1):
        results.append(ScoredCandidate(
            candidate_id=s["candidate_id"],
            score=s["rounded_score"],
            rank=rank_idx,
            reasoning=reasoning,
        ))
    profiler.stop()

    # --- Verify monotonicity ---
    if not verify_monotonic(results):
        print("WARNING: Monotonicity check failed, re-sorting...", file=sys.stderr)
        results = sorted(results, key=lambda x: (-x.score, x.candidate_id))
        for i, r in enumerate(results):
            results[i] = ScoredCandidate(r.candidate_id, r.score, i + 1, r.reasoning)

    # --- Write submission ---
    profiler.start("write_submission")
    write_submission(results, args.output)
    profiler.stop()

    # --- Validate ---
    profiler.start("validate")
    valid = run_validation(args.output)
    profiler.stop()

    # --- Profiling report ---
    elapsed = time.time() - t_total
    print("\n" + "=" * 60, file=sys.stderr)
    print(profiler.report(), file=sys.stderr)
    print(f"\nTotal pipeline time: {elapsed:.1f}s", file=sys.stderr)
    print(f"Top candidate: {results[0].candidate_id} (score={results[0].score:.4f})", file=sys.stderr)
    print(f"Bottom candidate: {results[-1].candidate_id} (score={results[-1].score:.4f})", file=sys.stderr)
    print(f"Output: {args.output}", file=sys.stderr)

    if not valid:
        sys.exit(1)


if __name__ == "__main__":
    main()
