"""Unit tests for the two-stage ranking pipeline."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.loader import _validate_candidate
from src.preprocess import normalize_skill_name, is_template_summary, extract_text_blob
from src.trap_detection import compute_trap_penalty
from src.feature_engineering import (
    compute_skill_score, compute_experience_score, compute_role_score,
    compute_signal_score, extract_features,
)
from src.scorer import compute_final_score
from src.ranker import rank_candidates, verify_monotonic, ScoredCandidate
from src.reasoning import generate_reasoning
from src.jd_parser import parse_jd_from_text as parse_job_description, get_jd_keywords
from src.retrieval import build_candidate_text, build_jd_text, BM25Index
from src.semantic_similarity import SemanticSimilarityEngine, TFIDFSemanticModel
from src.ltr_model import LTRModel
from src.profiler import Profiler


def make_candidate(**overrides):
    base = {
        "candidate_id": "CAND_0000100",
        "profile": {
            "anonymized_name": "Test Person",
            "headline": "AI Engineer | 6 years experience",
            "summary": "ML engineer with 6 years building production systems.",
            "location": "Bangalore",
            "country": "India",
            "years_of_experience": 6.0,
            "current_title": "AI Engineer",
            "current_company": "TechCorp",
            "current_company_size": "501-1000",
            "current_industry": "Software",
        },
        "career_history": [
            {
                "company": "TechCorp",
                "title": "AI Engineer",
                "start_date": "2022-01-01",
                "end_date": None,
                "duration_months": 48,
                "is_current": True,
                "industry": "Software",
                "company_size": "501-1000",
                "description": "Built ML ranking systems with embeddings and vector search.",
            }
        ],
        "education": [
            {
                "institution": "IIT Bombay",
                "degree": "B.Tech",
                "field_of_study": "Computer Science",
                "start_year": 2016,
                "end_year": 2020,
                "grade": "8.5 CGPA",
                "tier": "tier_1",
            }
        ],
        "skills": [
            {"name": "Python", "proficiency": "expert", "endorsements": 30, "duration_months": 72},
            {"name": "PyTorch", "proficiency": "advanced", "endorsements": 15, "duration_months": 48},
            {"name": "NLP", "proficiency": "advanced", "endorsements": 10, "duration_months": 36},
            {"name": "Embeddings", "proficiency": "advanced", "endorsements": 8, "duration_months": 24},
        ],
        "certifications": [],
        "languages": [{"language": "English", "proficiency": "professional"}],
        "redrob_signals": {
            "profile_completeness_score": 85.0,
            "signup_date": "2025-01-01",
            "last_active_date": "2026-06-20",
            "open_to_work_flag": True,
            "profile_views_received_30d": 50,
            "applications_submitted_30d": 5,
            "recruiter_response_rate": 0.8,
            "avg_response_time_hours": 12.0,
            "skill_assessment_scores": {"NLP": 85.0},
            "connection_count": 300,
            "endorsements_received": 40,
            "notice_period_days": 30,
            "expected_salary_range_inr_lpa": {"min": 20.0, "max": 35.0},
            "preferred_work_mode": "hybrid",
            "willing_to_relocate": True,
            "github_activity_score": 65.0,
            "search_appearance_30d": 100,
            "saved_by_recruiters_30d": 8,
            "interview_completion_rate": 0.85,
            "offer_acceptance_rate": 0.7,
            "verified_email": True,
            "verified_phone": True,
            "linkedin_connected": True,
        },
    }
    base.update(overrides)
    return base


def make_nontech_candidate(**overrides):
    cand = make_candidate(**overrides)
    cand["candidate_id"] = "CAND_0000200"
    cand["profile"]["current_title"] = "Marketing Manager"
    cand["profile"]["headline"] = "Marketing Manager | Driving business outcomes"
    cand["profile"]["summary"] = (
        "Professional with 8.0+ years of experience. I've spent my career in marketing manager "
        "roles, mostly focused on driving outcomes through process, people, and customer relationships. "
        "Lately I've been curious about how AI tools could augment my work."
    )
    cand["career_history"] = [
        {
            "company": "Acme Corp",
            "title": "Marketing Manager",
            "start_date": "2020-01-01",
            "end_date": None,
            "duration_months": 72,
            "is_current": True,
            "industry": "Manufacturing",
            "company_size": "201-500",
            "description": "Led demand generation and content marketing for B2B SaaS.",
        }
    ]
    cand["skills"] = [
        {"name": "Python", "proficiency": "intermediate", "endorsements": 0, "duration_months": 6},
        {"name": "NLP", "proficiency": "intermediate", "endorsements": 0, "duration_months": 3},
        {"name": "Embeddings", "proficiency": "beginner", "endorsements": 0, "duration_months": 2},
        {"name": "Fine-tuning LLMs", "proficiency": "beginner", "endorsements": 0, "duration_months": 1},
        {"name": "FAISS", "proficiency": "beginner", "endorsements": 0, "duration_months": 1},
        {"name": "Marketing", "proficiency": "expert", "endorsements": 50, "duration_months": 96},
    ]
    return cand


def make_honeypot_candidate():
    cand = make_candidate(candidate_id="CAND_0000300")
    cand["profile"]["current_title"] = "Civil Engineer"
    cand["profile"]["current_company"] = "Global AI Consulting"
    cand["profile"]["summary"] = (
        "Professional with 5.0+ years of experience. I've spent my career in civil engineer "
        "roles, mostly focused on project management. Lately I've been curious about how AI "
        "tools could augment my work."
    )
    cand["career_history"] = [
        {
            "company": "Global AI Consulting",
            "title": "Civil Engineer",
            "start_date": "2021-01-01",
            "end_date": None,
            "duration_months": 60,
            "is_current": True,
            "industry": "Civil Engineering",
            "company_size": "11-50",
            "description": "Managed construction projects.",
        }
    ]
    cand["skills"] = [
        {"name": "Machine Learning", "proficiency": "expert", "endorsements": 50, "duration_months": 60},
        {"name": "Deep Learning", "proficiency": "expert", "endorsements": 40, "duration_months": 60},
        {"name": "NLP", "proficiency": "expert", "endorsements": 35, "duration_months": 60},
        {"name": "Embeddings", "proficiency": "expert", "endorsements": 30, "duration_months": 60},
        {"name": "FAISS", "proficiency": "expert", "endorsements": 25, "duration_months": 60},
        {"name": "Fine-tuning LLMs", "proficiency": "expert", "endorsements": 20, "duration_months": 60},
    ]
    return cand


# --- Loader tests ---
def test_validate_candidate():
    cand = make_candidate()
    assert _validate_candidate(cand) is True
    bad = {"candidate_id": "bad"}
    assert _validate_candidate(bad) is False
    assert _validate_candidate(None) is False
    print("  PASS: test_validate_candidate")


def test_normalize_skill_name():
    assert normalize_skill_name("Python") == "python"
    assert normalize_skill_name("PyTorch") == "pytorch"
    assert normalize_skill_name("NLP") == "nlp"
    assert normalize_skill_name("Vector Database") == "vector databases"
    assert normalize_skill_name("FAISS") == "faiss"
    print("  PASS: test_normalize_skill_name")


def test_template_summary():
    assert is_template_summary("I've spent my career in marketing manager roles") is True
    assert is_template_summary("Curious about how AI tools could augment my work") is True
    assert is_template_summary("ML engineer with 6 years building production systems.") is False
    print("  PASS: test_template_summary")


# --- Feature engineering tests ---
def test_skill_score_tech():
    cand = make_candidate()
    score = compute_skill_score(cand)
    assert 0.0 <= score <= 1.0
    assert score > 0.3, f"Expected high skill score for AI engineer, got {score}"
    print(f"  PASS: test_skill_score_tech (score={score:.3f})")


def test_skill_score_with_jd_keywords():
    cand = make_candidate()
    jd_kw = {"all_wanted": {"python", "pytorch", "nlp", "embeddings", "ranking", "retrieval"}}
    score = compute_skill_score(cand, jd_keywords=jd_kw)
    assert score > 0.3, f"Expected higher score with JD keyword match, got {score}"
    print(f"  PASS: test_skill_score_with_jd_keywords (score={score:.3f})")


def test_skill_score_nontech():
    cand = make_nontech_candidate()
    score = compute_skill_score(cand)
    assert 0.0 <= score <= 1.0
    print(f"  PASS: test_skill_score_nontech (score={score:.3f})")


def test_experience_score():
    cand = make_candidate()
    score = compute_experience_score(cand)
    assert 0.0 <= score <= 1.0
    assert score > 0.5, f"Expected high experience score for 6yr AI engineer, got {score}"
    print(f"  PASS: test_experience_score (score={score:.3f})")


def test_role_score_tech():
    cand = make_candidate()
    score = compute_role_score(cand)
    assert 0.0 <= score <= 1.0
    assert score > 0.5, f"Expected high role score for AI engineer, got {score}"
    print(f"  PASS: test_role_score_tech (score={score:.3f})")


def test_role_score_nontech():
    cand = make_nontech_candidate()
    score = compute_role_score(cand)
    assert 0.0 <= score <= 1.0
    assert score < 0.3, f"Expected low role score for marketing manager, got {score}"
    print(f"  PASS: test_role_score_nontech (score={score:.3f})")


def test_signal_score():
    cand = make_candidate()
    score = compute_signal_score(cand)
    assert 0.0 <= score <= 1.0
    print(f"  PASS: test_signal_score (score={score:.3f})")


def test_extract_features_with_semantic():
    cand = make_candidate()
    features = extract_features(cand, semantic_score=0.75)
    assert "semantic_score" in features
    assert features["semantic_score"] == 0.75
    print(f"  PASS: test_extract_features_with_semantic")


# --- Trap detection tests ---
def test_trap_penalty_clean():
    cand = make_candidate()
    penalty = compute_trap_penalty(cand)
    assert 0.0 <= penalty <= 0.5
    assert penalty < 0.1, f"Expected low trap penalty for clean candidate, got {penalty}"
    print(f"  PASS: test_trap_penalty_clean (penalty={penalty:.3f})")


def test_trap_penalty_nontech():
    cand = make_nontech_candidate()
    penalty = compute_trap_penalty(cand)
    assert 0.0 <= penalty <= 0.5
    assert penalty > 0.05, f"Expected trap penalty for marketing manager with AI keywords, got {penalty}"
    print(f"  PASS: test_trap_penalty_nontech (penalty={penalty:.3f})")


def test_trap_penalty_honeypot():
    cand = make_honeypot_candidate()
    penalty = compute_trap_penalty(cand)
    assert penalty > 0.1, f"Expected significant trap penalty for honeypot, got {penalty}"
    print(f"  PASS: test_trap_penalty_honeypot (penalty={penalty:.3f})")


# --- Scorer tests ---
def test_final_score_tech():
    cand = make_candidate()
    features = extract_features(cand)
    score = compute_final_score(features)
    assert 0.0 <= score <= 1.0
    assert score > 0.4, f"Expected high final score for AI engineer, got {score}"
    print(f"  PASS: test_final_score_tech (score={score:.3f})")


def test_final_score_nontech():
    cand = make_nontech_candidate()
    features = extract_features(cand)
    score = compute_final_score(features)
    assert 0.0 <= score <= 1.0
    print(f"  PASS: test_final_score_nontech (score={score:.3f})")


def test_final_score_with_ltr():
    cand = make_candidate()
    features = extract_features(cand)
    score = compute_final_score(features, use_ltr=True, ltr_score=0.8)
    assert 0.0 <= score <= 1.0
    assert score > 0.4, f"Expected high score with LTR, got {score}"
    print(f"  PASS: test_final_score_with_ltr (score={score:.3f})")


# --- Ranking tests ---
def test_ranking():
    tech = make_candidate()
    nontech = make_nontech_candidate()
    scored = []
    for cand in [tech, nontech]:
        features = extract_features(cand)
        score = compute_final_score(features)
        scored.append({"candidate_id": cand["candidate_id"], "score": score, "features": features, "candidate": cand})
    results = rank_candidates(scored)
    assert len(results) == 2
    assert results[0].candidate_id == "CAND_0000100"
    assert results[0].rank == 1
    assert results[0].score >= results[1].score
    print(f"  PASS: test_ranking")


def test_verify_monotonic():
    results = [
        ScoredCandidate("CAND_0000100", 0.8, 1, "reason1"),
        ScoredCandidate("CAND_0000200", 0.7, 2, "reason2"),
    ]
    assert verify_monotonic(results) is True
    bad = [
        ScoredCandidate("CAND_0000100", 0.7, 1, "r"),
        ScoredCandidate("CAND_0000200", 0.8, 2, "r"),
    ]
    assert verify_monotonic(bad) is False
    print(f"  PASS: test_verify_monotonic")


# --- Reasoning tests ---
def test_reasoning():
    cand = make_candidate()
    features = extract_features(cand)
    reasoning = generate_reasoning(cand, features)
    assert len(reasoning) > 10
    assert len(reasoning) < 200
    print(f"  PASS: test_reasoning (len={len(reasoning)})")


def test_reasoning_varied():
    cand1 = make_candidate()
    cand2 = make_nontech_candidate()
    f1 = extract_features(cand1)
    f2 = extract_features(cand2)
    r1 = generate_reasoning(cand1, f1)
    r2 = generate_reasoning(cand2, f2)
    assert r1 != r2, "Reasoning should differ between candidates"
    print(f"  PASS: test_reasoning_varied")


# --- JD Parser tests ---
def test_jd_parser_basic():
    jd_text = (
        "Senior AI Engineer\n"
        "Required: Python, PyTorch, NLP, embeddings, ranking systems\n"
        "Preferred: Spark, Docker, Kubernetes\n"
        "5-9 years of experience\n"
        "Location: Pune, India"
    )
    reqs = parse_job_description(jd_text)
    assert "python" in reqs.required_skills
    assert "pytorch" in reqs.required_skills
    assert "spark" in reqs.preferred_skills or "docker" in reqs.preferred_skills
    print(f"  PASS: test_jd_parser_basic ({len(reqs.required_skills)} required, {len(reqs.preferred_skills)} preferred)")


def test_jd_parser_empty():
    reqs = parse_job_description("")
    assert len(reqs.required_skills) == 0
    print(f"  PASS: test_jd_parser_empty")


# --- Retrieval tests ---
def test_build_candidate_text():
    cand = make_candidate()
    text = build_candidate_text(cand)
    assert "python" in text.lower()
    assert "ai engineer" in text.lower()
    print(f"  PASS: test_build_candidate_text")


def test_build_jd_text():
    reqs = parse_job_description("Python, PyTorch, NLP, embeddings")
    jd_kw = get_jd_keywords(reqs)
    text = build_jd_text(jd_kw)
    assert "python" in text.lower()
    print(f"  PASS: test_build_jd_text")


def test_bm25_index():
    candidates = [make_candidate(), make_nontech_candidate()]
    documents = [(c["candidate_id"], build_candidate_text(c)) for c in candidates]
    bm25 = BM25Index()
    bm25.build(documents)
    query = "python pytorch nlp embeddings"
    scores = bm25.search(query, top_k=2)
    assert len(scores) >= 1
    assert scores[0][1] >= 0
    print(f"  PASS: test_bm25_index (found {len(scores)} results)")


# --- Semantic similarity tests ---
def test_tfidf_semantic_model():
    model = TFIDFSemanticModel()
    texts = ["machine learning engineer with python", "marketing professional"]
    ids = ["CAND_0000100", "CAND_0000200"]
    model.fit(texts, ids)
    results = model.query("python machine learning engineer", top_k=2)
    assert len(results) == 2
    assert results[0][0] == "CAND_0000100"
    print(f"  PASS: test_tfidf_semantic_model (top={results[0][0]}, score={results[0][1]:.3f})")


def test_semantic_engine_tfidf_fallback():
    engine = SemanticSimilarityEngine()
    candidates = [make_candidate(), make_nontech_candidate()]
    jd_text = "python machine learning engineer"
    engine.initialize(candidates, jd_text)
    assert engine.backend == "tfidf"
    scores = engine.get_scores(candidates, jd_text)
    assert len(scores) == 2
    assert scores["CAND_0000100"] > scores["CAND_0000200"]
    print(f"  PASS: test_semantic_engine_tfidf_fallback (scores={[f'{s:.3f}' for s in scores.values()]})")


# --- LTR model tests ---
def test_ltr_model_lightgbm():
    model = LTRModel(backend="lightgbm")
    # LTR requires 20+ samples for training, so this tests initialization and prediction
    candidates = [make_candidate(), make_nontech_candidate()]
    features_list = [extract_features(c) for c in candidates]
    jd_kw = {"required": {"python", "pytorch"}, "experience_range": [5, 9]}
    model.fit(candidates, features_list, jd_kw)
    if model.is_fitted:
        preds = model.predict(candidates, features_list)
        assert len(preds) == 2
        print(f"  PASS: test_ltr_model_lightgbm (trained, preds={[f'{p:.3f}' for p in preds]})")
    else:
        # With only 2 samples, not enough high-confidence data for training
        preds = model.predict(candidates, features_list)
        assert len(preds) == 2
        print(f"  PASS: test_ltr_model_lightgbm (unfitted, predict returns defaults {[f'{p:.3f}' for p in preds]})")


def test_ltr_model_xgboost():
    model = LTRModel(backend="xgboost")
    candidates = [make_candidate(), make_nontech_candidate()]
    features_list = [extract_features(c) for c in candidates]
    jd_kw = {"required": {"python", "pytorch"}, "experience_range": [5, 9]}
    model.fit(candidates, features_list, jd_kw)
    if model.is_fitted:
        preds = model.predict(candidates, features_list)
        assert len(preds) == 2
        print(f"  PASS: test_ltr_model_xgboost (trained, preds={[f'{p:.3f}' for p in preds]})")
    else:
        preds = model.predict(candidates, features_list)
        assert len(preds) == 2
        print(f"  PASS: test_ltr_model_xgboost (unfitted, predict returns defaults)")


# --- Profiler tests ---
def test_profiler():
    profiler = Profiler()
    profiler.start("test_stage")
    import time; time.sleep(0.01)
    profiler.stop()
    report = profiler.report()
    assert "test_stage" in report
    print(f"  PASS: test_profiler")


# --- Run all ---
def run_all():
    print("Running unit tests...")
    print("\n--- Loader & Preprocess ---")
    test_validate_candidate()
    test_normalize_skill_name()
    test_template_summary()

    print("\n--- Feature Engineering ---")
    test_skill_score_tech()
    test_skill_score_with_jd_keywords()
    test_skill_score_nontech()
    test_experience_score()
    test_role_score_tech()
    test_role_score_nontech()
    test_signal_score()
    test_extract_features_with_semantic()

    print("\n--- Trap Detection ---")
    test_trap_penalty_clean()
    test_trap_penalty_nontech()
    test_trap_penalty_honeypot()

    print("\n--- Scorer ---")
    test_final_score_tech()
    test_final_score_nontech()
    test_final_score_with_ltr()

    print("\n--- Ranking ---")
    test_ranking()
    test_verify_monotonic()

    print("\n--- Reasoning ---")
    test_reasoning()
    test_reasoning_varied()

    print("\n--- JD Parser ---")
    test_jd_parser_basic()
    test_jd_parser_empty()

    print("\n--- Retrieval ---")
    test_build_candidate_text()
    test_build_jd_text()
    test_bm25_index()

    print("\n--- Semantic Similarity ---")
    test_tfidf_semantic_model()
    test_semantic_engine_tfidf_fallback()

    print("\n--- LTR Model ---")
    test_ltr_model_lightgbm()
    test_ltr_model_xgboost()

    print("\n--- Profiler ---")
    test_profiler()

    print(f"\n{'='*50}")
    print("All tests passed!")


if __name__ == "__main__":
    run_all()
