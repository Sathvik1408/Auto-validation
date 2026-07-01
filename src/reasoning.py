"""Reasoning generator: 1-2 sentences, varied structure, no hallucination."""

import hashlib
from .preprocess import (
    normalize_skill_name, CORE_AI_SKILLS, SECONDARY_AI_SKILLS,
    days_since, is_template_summary, PROFICIENCY_WEIGHTS, TODAY,
)

OPENING_TEMPLATES = [
    "{yoe:.1f} years as {title} at {company}, specializing in {skills}",
    "{yoe:.1f}-year {title_lower} with deep expertise in {skills}",
    "Strong {title} background ({yoe:.1f}yr) with core skills in {skills}",
    "{yoe:.1f}yr {title} at {company}; {n_core} AI core competencies including {skills}",
    "Experienced {title_lower} ({yoe:.1f}yr) with production-level {skills} skills",
]

BEHAVIORAL_TEMPLATES = [
    "Open to work with {response:.0%} recruiter response rate",
    "Active candidate ({response:.0%} response rate); {recency_desc}",
    "Strong engagement: {response:.0%} response rate, {github_desc}",
    "Available and responsive ({response:.0%} response rate)",
    "Highly responsive ({response:.0%} response rate) with {github_desc}",
]

CONCERN_TEMPLATES = [
    "Concern: {concern}",
    "Flag: {concern}",
    "Caution: {concern}",
    "Note: {concern}",
    "Slight concern about {concern}",
]


def generate_reasoning(candidate: dict, features: dict) -> str:
    profile = candidate.get("profile", {})
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})

    yoe = profile.get("years_of_experience", 0)
    current_title = profile.get("current_title", "Unknown")
    current_company = profile.get("current_company", "")

    ai_skills_found = []
    for sk in skills:
        norm = normalize_skill_name(sk.get("name", ""))
        prof = sk.get("proficiency", "beginner")
        endo = sk.get("endorsements", 0)
        if norm in CORE_AI_SKILLS:
            ai_skills_found.append((norm, prof, endo))

    ai_skills_found.sort(key=lambda x: (
        {"expert": 4, "advanced": 3, "intermediate": 2, "beginner": 1}.get(x[1], 0),
        x[2]
    ), reverse=True)

    top_skills = []
    seen = set()
    for norm, prof, endo in ai_skills_found:
        if norm not in seen:
            seen.add(norm)
            top_skills.append(norm)
        if len(top_skills) >= 3:
            break

    skill_str = ", ".join(top_skills[:3]) if top_skills else "general software engineering"
    n_core = len(ai_skills_found)

    template_idx = int(hashlib.md5(profile.get("candidate_id", "").encode()).hexdigest(), 16) % len(OPENING_TEMPLATES)
    opening = OPENING_TEMPLATES[template_idx].format(
        yoe=yoe,
        title=current_title,
        title_lower=current_title.lower(),
        company=current_company or "multiple companies",
        skills=skill_str,
        n_core=n_core,
    )

    response_rate = signals.get("recruiter_response_rate", 0)
    open_to_work = signals.get("open_to_work_flag", False)
    last_active = signals.get("last_active_date", "")
    notice = signals.get("notice_period_days", 0)
    github = signals.get("github_activity_score", -1)

    days = days_since(last_active)
    if days is not None:
        if days <= 14:
            recency_desc = "very recently active"
        elif days <= 30:
            recency_desc = "active within the past month"
        elif days <= 60:
            recency_desc = "moderately active"
        elif days <= 90:
            recency_desc = "somewhat inactive"
        elif days <= 180:
            recency_desc = f"last active {int(days)} days ago"
        else:
            recency_desc = f"inactive for {int(days)} days"
    else:
        recency_desc = "activity unknown"

    github_desc = "strong GitHub presence" if github >= 50 else "active on GitHub" if github >= 20 else "limited GitHub activity"

    behavioral_idx = int(hashlib.md5(profile.get("candidate_id", "x").encode()).hexdigest(), 16) % len(BEHAVIORAL_TEMPLATES)
    if open_to_work and response_rate >= 0.5:
        behavioral = BEHAVIORAL_TEMPLATES[behavioral_idx].format(
            response=response_rate,
            recency_desc=recency_desc,
            github_desc=github_desc,
        )
    elif open_to_work:
        behavioral = f"Open to work; {recency_desc}"
    elif response_rate >= 0.5:
        behavioral = f"Responsive candidate ({response_rate:.0%} response rate)"
    else:
        behavioral = f"{recency_desc.capitalize()}"

    concerns = []
    if notice > 90:
        concerns.append(f"{notice}-day notice period")
    elif notice > 60:
        concerns.append(f"{notice}-day notice")

    trap_pen = features.get("trap_penalty", 0)
    if trap_pen > 0.15:
        if is_template_summary(profile.get("summary", "")):
            concerns.append("generic AI-curious summary")
        nontech = profile.get("current_title", "").lower()
        if any(nt in nontech for nt in ["marketing", "hr", "accountant", "civil engineer", "operations"]):
            concerns.append("non-technical background")

    if concerns:
        concern_idx = int(hashlib.md5(profile.get("candidate_id", "y").encode()).hexdigest(), 16) % len(CONCERN_TEMPLATES)
        concern_str = "; ".join(concerns)
        ending = CONCERN_TEMPLATES[concern_idx].format(concern=concern_str)
    else:
        ending = ""

    parts = [opening, behavioral]
    if ending:
        parts.append(ending)

    return ". ".join(p for p in parts if p) + "."


def generate_reasoning_batch(candidates: list, features_list: list) -> list:
    return [generate_reasoning(c, f) for c, f in zip(candidates, features_list)]
