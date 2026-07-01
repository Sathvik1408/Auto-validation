#!/usr/bin/env python3
"""Helper script to write feature_engineering.py"""
import os

CONTENT = r'''"""Feature engineering: skill match, experience, role relevance, behavioral signals, semantic similarity."""

from .preprocess import (
    CORE_AI_SKILLS, SECONDARY_AI_SKILLS, NON_TECH_TITLES, HIGH_RELEVANCE_TITLES,
    MEDIUM_RELEVANCE_TITLES, TEMPLATE_SUMMARY_PATTERNS, PROFICIENCY_WEIGHTS,
    normalize_skill_name, is_template_summary, days_since, extract_text_blob,
    get_all_titles, get_all_descriptions, TODAY,
)

TECH_FIELD_OF_STUDY = frozenset({
    "computer science", "computer engineering", "information technology",
    "data science", "machine learning", "artificial intelligence",
    "electronics", "electronics and communication", "electrical engineering",
    "software engineering", "mathematics", "statistics", "physics",
    "computing", "information science",
})

NON_TECH_FIELD_OF_STUDY = frozenset({
    "civil engineering", "mechanical engineering", "chemical engineering",
    "biotechnology", "mechanics", "automobile engineering",
    "textile engineering", "metallurgy", "agriculture",
    "fashion design", "interior design", "fine arts",
    "business administration", "mba", "commerce", "economics",
    "accounting", "finance", "marketing",
    "journalism", "mass communication", "english literature",
    "history", "political science", "sociology", "psychology",
    "chemistry", "biology", "pharmacy", "nursing",
})


def compute_skill_score(candidate, jd_keywords=None):
    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    career_history = candidate.get("career_history", [])
    all_titles_text = " ".join(
        [profile.get("headline", ""), profile.get("summary", "")]
        + [ch.get("title", "") for ch in career_history]
        + [ch.get("description", "") for ch in career_history]
    ).lower()
    wanted_skills = set()
    if jd_keywords:
        wanted_skills = jd_keywords.get("all_wanted", set())
    skill_names = set()
    weighted_score = 0.0
    max_possible = 0.0
    for skill in skills:
        name = skill.get("name", "")
        proficiency = skill.get("proficiency", "beginner")
        endorsements = skill.get("endorsements", 0)
        duration = skill.get("duration_months", 0)
        normalized = normalize_skill_name(name)
        if normalized in skill_names:
            continue
        skill_names.add(normalized)
        if normalized in CORE_AI_SKILLS:
            base = 1.0
        elif normalized in SECONDARY_AI_SKILLS:
            base = 0.6
        else:
            base = 0.0
        prof_weight = PROFICIENCY_WEIGHTS.get(proficiency, 0.25)
        endorse_bonus = min(endorsements / 20.0, 1.0) * 0.3
        duration_bonus = min(duration / 36.0, 1.0) * 0.2
        if base > 0:
            weighted_score += base * prof_weight + endorse_bonus + duration_bonus
            max_possible += 1.5
    text_bonus = 0.0
    for kw in CORE_AI_SKILLS:
        if len(kw) > 2 and kw in all_titles_text and kw not in skill_names:
            text_bonus += 0.02
    if max_possible > 0:
        raw = (weighted_score / max_possible) * 0.85 + text_bonus
    else:
        raw = text_bonus
    n_core = sum(1 for s in skill_names if s in CORE_AI_SKILLS)
    n_secondary = sum(1 for s in skill_names if s in SECONDARY_AI_SKILLS)
    breadth_bonus = min((n_core * 0.04 + n_secondary * 0.02), 0.15)
    raw += breadth_bonus
    jd_match_bonus = 0.0
    if wanted_skills:
        matched = len(skill_names & wanted_skills)
        jd_match_bonus = min(matched / max(len(wanted_skills), 1) * 0.15, 0.15)
    raw += jd_match_bonus
    return min(raw, 1.0)


def compute_experience_score(candidate):
    profile = candidate.get("profile", {})
    yoe = profile.get("years_of_experience", 0)
    career_history = candidate.get("career_history", [])
    education = candidate.get("education", [])
    if yoe <= 0:
        return 0.0
    if 5 <= yoe <= 9:
        yoe_score = 1.0
    elif 4 <= yoe < 5:
        yoe_score = 0.7
    elif 9 < yoe <= 12:
        yoe_score = 0.7
    elif 3 <= yoe < 4:
        yoe_score = 0.4
    elif 12 < yoe <= 18:
        yoe_score = 0.4
    elif yoe > 18:
        yoe_score = 0.25
    elif yoe < 3:
        yoe_score = 0.1
    else:
        yoe_score = 0.3
    ai_role_months = 0
    total_months = 0
    for ch in career_history:
        dur = ch.get("duration_months", 0)
        total_months += dur
        title = ch.get("title", "").lower()
        desc = ch.get("description", "").lower()
        combined = title + " " + desc
        is_ai = any(kw in combined for kw in [
            "machine learning", "ml engineer", "ai engineer", "data scien",
            "deep learning", "nlp", "natural language", "recommendation",
            "search engineer", "retrieval", "ranking", "computer vision",
            "data engineer", "mlops", "software engineer", "backend engineer",
            "full stack", "fullstack", "platform engineer",
        ])
        if is_ai:
            ai_role_months += dur
    ai_ratio = ai_role_months / total_months if total_months > 0 else 0.0
    ai_ratio_score = min(ai_ratio * 1.2, 1.0)
    edu_bonus = 0.0
    for edu in education:
        field = edu.get("field_of_study", "").lower()
        degree = edu.get("degree", "").lower()
        if any(tf in field for tf in TECH_FIELD_OF_STUDY):
            if "phd" in degree or "doctorate" in degree:
                edu_bonus = 0.1
            elif any(kw in degree for kw in ["master", "m.sc", "m.tech", "m.e.", "m.s."]):
                edu_bonus = max(edu_bonus, 0.05)
            elif any(kw in degree for kw in ["bachelor", "b.tech", "b.e.", "b.sc"]):
                edu_bonus = max(edu_bonus, 0.02)
    final = yoe_score * 0.65 + ai_ratio_score * 0.30 + edu_bonus
    return min(final, 1.0)


def compute_role_score(candidate):
    profile = candidate.get("profile", {})
    all_titles = get_all_titles(candidate)
    all_titles_lower = [t.lower() for t in all_titles]
    current_title = profile.get("current_title", "").lower()
    summary = profile.get("summary", "")
    has_template = is_template_summary(summary)
    n_high = sum(1 for t in all_titles_lower if any(hrt in t for hrt in HIGH_RELEVANCE_TITLES))
    n_medium = sum(1 for t in all_titles_lower if any(mrt in t for mrt in MEDIUM_RELEVANCE_TITLES))
    n_non_tech = sum(1 for t in all_titles_lower if any(ntt in t for ntt in NON_TECH_TITLES))
    total = max(len(all_titles_lower), 1)
    current_is_high = any(hrt in current_title for hrt in HIGH_RELEVANCE_TITLES)
    current_is_medium = any(mrt in current_title for mrt in MEDIUM_RELEVANCE_TITLES)
    current_is_nontech = any(ntt in current_title for ntt in NON_TECH_TITLES)
    if current_is_high:
        title_score = 1.0
    elif current_is_medium:
        title_score = 0.6
    elif current_is_nontech:
        title_score = 0.05
    else:
        title_score = 0.3
    trajectory_score = 0.0
    if n_high > 0:
        trajectory_score = min(n_high / total, 1.0)
    elif n_medium > 0:
        trajectory_score = min(n_medium / total * 0.6, 0.6)
    elif n_non_tech == total:
        trajectory_score = 0.0
    else:
        trajectory_score = 0.2
    desc_text = get_all_descriptions(candidate)
    ai_desc_score = 0.0
    ai_desc_keywords = [
        "machine learning", "ml model", "deep learning", "neural network",
        "embedding", "vector", "retrieval", "ranking", "search system",
        "recommendation", "nlp", "language model", "fine-tun",
        "production ml", "ml system", "inference", "training",
        "feature engineering", "data pipeline", "a/b test",
        "evaluation metric", "precision", "recall", "ndcg",
        "information retrieval", "bm25", "transformer",
    ]
    desc_hits = sum(1 for kw in ai_desc_keywords if kw in desc_text)
    if desc_hits >= 5:
        ai_desc_score = 0.8
    elif desc_hits >= 3:
        ai_desc_score = 0.5
    elif desc_hits >= 1:
        ai_desc_score = 0.25
    industry = profile.get("current_industry", "").lower()
    tech_industry = any(ti in industry for ti in [
        "software", "technology", "tech", "ai", "fintech",
        "information technology", "data", "analytics",
        "internet", "saas", "computer", "it services",
    ])
    industry_score = 0.5 if tech_industry else 0.15
    template_penalty = -0.25 if has_template else 0.0
    final = title_score * 0.35 + trajectory_score * 0.25 + ai_desc_score * 0.25 + industry_score * 0.15 + template_penalty
    if n_non_tech == total and n_high == 0:
        final = min(final, 0.15)
    return max(0.0, min(final, 1.0))


def compute_signal_score(candidate):
    signals = candidate.get("redrob_signals", {})
    open_to_work = 1.0 if signals.get("open_to_work_flag", False) else 0.0
    response_rate = signals.get("recruiter_response_rate", 0.0)
    github_score = signals.get("github_activity_score", -1)
    interview_rate = signals.get("interview_completion_rate", 0.0)
    last_active = signals.get("last_active_date", "")
    saved = signals.get("saved_by_recruiters_30d", 0)
    notice = signals.get("notice_period_days", 90)
    completeness = signals.get("profile_completeness_score", 0)
    assessments = signals.get("skill_assessment_scores", {})
    views = signals.get("profile_views_received_30d", 0)
    recency = 0.0
    days = days_since(last_active)
    if days is not None:
        if days <= 14:
            recency = 1.0
        elif days <= 30:
            recency = 0.85
        elif days <= 60:
            recency = 0.7
        elif days <= 90:
            recency = 0.5
        elif days <= 180:
            recency = 0.25
        else:
            recency = 0.05
    github_norm = max(0, github_score) / 80.0 if github_score >= 0 else 0.0
    github_norm = min(github_norm, 1.0)
    if notice <= 15:
        notice_penalty = 1.0
    elif notice <= 30:
        notice_penalty = 0.85
    elif notice <= 60:
        notice_penalty = 0.6
    elif notice <= 90:
        notice_penalty = 0.35
    elif notice <= 120:
        notice_penalty = 0.15
    else:
        notice_penalty = 0.05
    assess_score = 0.0
    if assessments:
        scores = [v for v in assessments.values() if isinstance(v, (int, float))]
        if scores:
            assess_score = min(sum(scores) / len(scores) / 100.0, 1.0)
    saved_norm = min(saved / 10.0, 1.0)
    completeness_norm = completeness / 100.0
    views_norm = min(views / 100.0, 1.0)
    final = (
        open_to_work * 0.08 + response_rate * 0.15 + github_norm * 0.10 +
        interview_rate * 0.12 + recency * 0.18 + notice_penalty * 0.12 +
        completeness_norm * 0.10 + assess_score * 0.05 + saved_norm * 0.05 + views_norm * 0.05
    )
    return max(0.0, min(final, 1.0))


def extract_features(candidate, jd_keywords=None, semantic_score=0.0, trap_penalty=None):
    from .trap_detection import compute_trap_penalty
    skill_score = compute_skill_score(candidate, jd_keywords)
    experience_score = compute_experience_score(candidate)
    role_score = compute_role_score(candidate)
    signal_score = compute_signal_score(candidate)
    if trap_penalty is None:
        trap_penalty = compute_trap_penalty(candidate)
    return {
        "skill_score": skill_score,
        "experience_score": experience_score,
        "role_score": role_score,
        "signal_score": signal_score,
        "semantic_score": semantic_score,
        "trap_penalty": trap_penalty,
    }
'''

target = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "src", "feature_engineering.py"
)
target = os.path.normpath(target)
with open(target, "w", encoding="utf-8") as f:
    f.write(CONTENT)
print(f"Written to {target}")
