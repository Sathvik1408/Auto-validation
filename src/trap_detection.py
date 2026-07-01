"""Trap detection: honeypots, keyword stuffers, contradictory profiles."""

import re
from .preprocess import (
    CORE_AI_SKILLS, NON_TECH_TITLES, HIGH_RELEVANCE_TITLES,
    normalize_skill_name, is_template_summary, days_since,
    get_all_titles, get_all_descriptions,
)

HONEYPOT_COMPANIES = frozenset({
    "stark industries", "wayne enterprises", "dunder mifflin",
    "acme corp", "globex inc", "initech", "pied piper", "hooli",
})


def compute_trap_penalty(candidate: dict) -> float:
    """Compute trap penalty 0.0-0.5 for suspicious profiles."""
    penalty = 0.0
    profile = candidate.get("profile", {})
    career_history = candidate.get("career_history", [])
    skills = candidate.get("skills", [])
    signals = candidate.get("redrob_signals", {})

    current_title = profile.get("current_title", "").lower()
    all_titles = [t.lower() for t in get_all_titles(candidate)]
    all_titles_set = set(all_titles)

    skill_names = set()
    for s in skills:
        norm = normalize_skill_name(s.get("name", ""))
        skill_names.add(norm)

    n_core = sum(1 for s in skill_names if s in CORE_AI_SKILLS)
    n_non_tech = sum(1 for t in all_titles_set if any(ntt in t for ntt in NON_TECH_TITLES))
    n_high = sum(1 for t in all_titles_set if any(hrt in t for hrt in HIGH_RELEVANCE_TITLES))

    is_nontech_title = any(ntt in current_title for ntt in NON_TECH_TITLES)

    if n_core >= 6 and is_nontech_title and n_high == 0:
        penalty += 0.30

    if is_nontech_title and n_high == 0 and n_core >= 3:
        penalty += 0.10

    if is_template_summary(profile.get("summary", "")):
        penalty += 0.10

    title_desc_mismatch = 0
    for ch in career_history:
        ch_title = ch.get("title", "").lower()
        ch_desc = ch.get("description", "").lower()
        ct_match = any(ntt in ch_title for ntt in NON_TECH_TITLES)
        ct_desc_ai = any(kw in ch_desc for kw in [
            "mechanical engineering", "hardware-product", "cad", "solidworks",
            "brand design", "graphic design", "adobe suite",
            "customer support", "support agent", "tier-1",
            "content writing", "seo strategy", "editorial",
            "accounting", "financial reporting", "tax filings",
            "business analyst", "consulting",
        ])
        if ct_match and ct_desc_ai:
            title_desc_mismatch += 1

    if title_desc_mismatch >= 2:
        penalty += 0.15
    elif title_desc_mismatch == 1:
        penalty += 0.05

    all_nontech = n_non_tech == len(all_titles_set) and len(all_titles_set) > 0
    if all_nontech and n_core >= 4:
        penalty += 0.15
    elif all_nontech and n_core >= 2:
        penalty += 0.05

    skill_endorse_zero = sum(
        1 for s in skills
        if s.get("endorsements", 0) == 0 and normalize_skill_name(s.get("name", "")) in CORE_AI_SKILLS
    )
    if skill_endorse_zero >= 4 and n_core >= 5:
        penalty += 0.05

    for skill in skills:
        dur = skill.get("duration_months", 0)
        if dur > 60:
            total_yoe = profile.get("years_of_experience", 0)
            if total_yoe > 0 and dur > total_yoe * 12 + 12:
                penalty += 0.1
                break

    honeypot_company = profile.get("current_company", "").lower()
    if any(hc in honeypot_company for hc in HONEYPOT_COMPANIES):
        penalty += 0.05

    last_active = signals.get("last_active_date", "")
    days = days_since(last_active)
    response_rate = signals.get("recruiter_response_rate", 0)
    if days is not None and days > 180 and response_rate < 0.15:
        penalty += 0.10

    notice = signals.get("notice_period_days", 90)
    if notice > 120:
        penalty += 0.05

    education = candidate.get("education", [])
    for edu in education:
        start_y = edu.get("start_year", 0)
        end_y = edu.get("end_year", 0)
        if start_y and end_y and end_y < start_y:
            penalty += 0.05
            break

    yoe = profile.get("years_of_experience", 0)
    if education and yoe > 0:
        earliest_edu_end = min(e.get("end_year", 2030) for e in education)
        if earliest_edu_end > 0:
            career_start_approx = 2026 - yoe
            if earliest_edu_end > career_start_approx + 3:
                penalty += 0.05

    return min(penalty, 0.50)


def detect_honeypot(candidate: dict) -> bool:
    """Quick honeypot check: returns True if profile looks fake."""
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})

    honeypot_company = profile.get("current_company", "").lower()
    if any(hc in honeypot_company for hc in HONEYPOT_COMPANIES):
        return True

    skills = candidate.get("skills", [])
    yoe = profile.get("years_of_experience", 0)
    if yoe > 0:
        for s in skills:
            dur = s.get("duration_months", 0)
            if dur > yoe * 12 + 24:
                return True

    all_skills_expert = all(
        s.get("proficiency") == "expert" for s in skills
    ) if skills else False
    all_zero_endo = all(
        s.get("endorsements", 0) == 0 for s in skills
    ) if skills else False
    if all_skills_expert and all_zero_endo and len(skills) >= 5:
        return True

    return False
