"""Streaming JSONL loader with schema validation and malformed row handling."""

import gzip
import json
import sys
from pathlib import Path
from typing import Iterator

REQUIRED_TOP_LEVEL = {"candidate_id", "profile", "career_history", "education", "skills", "redrob_signals"}
REQUIRED_PROFILE = {"anonymized_name", "headline", "summary", "location", "country",
                    "years_of_experience", "current_title", "current_company",
                    "current_company_size", "current_industry"}
REQUIRED_SIGNALS = {"profile_completeness_score", "signup_date", "last_active_date",
                    "open_to_work_flag", "recruiter_response_rate", "notice_period_days",
                    "github_activity_score", "interview_completion_rate",
                    "saved_by_recruiters_30d", "skill_assessment_scores"}


def _validate_candidate(cand: dict) -> bool:
    if not isinstance(cand, dict):
        return False
    if not REQUIRED_TOP_LEVEL.issubset(cand.keys()):
        return False
    profile = cand.get("profile")
    if not isinstance(profile, dict) or not REQUIRED_PROFILE.issubset(profile.keys()):
        return False
    if not isinstance(cand.get("career_history"), list) or len(cand["career_history"]) == 0:
        return False
    if not isinstance(cand.get("skills"), list):
        return False
    signals = cand.get("redrob_signals")
    if not isinstance(signals, dict) or not REQUIRED_SIGNALS.issubset(signals.keys()):
        return False
    cid = cand.get("candidate_id", "")
    if not isinstance(cid, str) or not cid.startswith("CAND_"):
        return False
    return True


def stream_candidates(filepath: str) -> Iterator[dict]:
    path = Path(filepath)
    open_fn = gzip.open if path.suffix == ".gz" else open
    mode = "rt" if path.suffix == ".gz" else "r"
    total = 0
    valid = 0
    skipped = 0
    with open_fn(filepath, mode, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            total += 1
            try:
                cand = json.loads(line)
                if _validate_candidate(cand):
                    valid += 1
                    yield cand
                else:
                    skipped += 1
            except (json.JSONDecodeError, ValueError):
                skipped += 1
    print(f"Loader: {total} lines read, {valid} valid, {skipped} skipped", file=sys.stderr)


def load_all_candidates(filepath: str) -> list:
    return list(stream_candidates(filepath))
