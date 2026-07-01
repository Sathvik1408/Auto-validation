"""Weighted scoring formula with clamping."""

from .preprocess import days_since, is_template_summary


def compute_final_score(features: dict, use_ltr: bool = False, ltr_score: float = 0.0) -> float:
    if use_ltr and ltr_score > 0:
        weighted = (
            0.30 * features.get("skill_score", 0) +
            0.20 * features.get("semantic_score", 0) +
            0.15 * features.get("experience_score", 0) +
            0.15 * features.get("role_score", 0) +
            0.20 * features.get("signal_score", 0) -
            features.get("trap_penalty", 0)
        )
        combined = 0.6 * weighted + 0.4 * ltr_score
    else:
        combined = (
            0.30 * features.get("skill_score", 0) +
            0.20 * features.get("semantic_score", 0) +
            0.15 * features.get("experience_score", 0) +
            0.15 * features.get("role_score", 0) +
            0.20 * features.get("signal_score", 0) -
            features.get("trap_penalty", 0)
        )
    return max(0.0, min(1.0, combined))
