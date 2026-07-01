"""Ranking: sort candidates, tie-break by candidate_id, extract top 100."""

from typing import NamedTuple

TOP_N = 100


class ScoredCandidate(NamedTuple):
    candidate_id: str
    score: float
    rank: int
    reasoning: str


def rank_candidates(scored: list[dict]) -> list[ScoredCandidate]:
    for s in scored:
        s["rounded_score"] = round(s["score"], 4)
    sorted_scored = sorted(scored, key=lambda x: (-x["rounded_score"], x["candidate_id"]))
    top_100 = sorted_scored[:TOP_N]

    results = []
    for rank_idx, s in enumerate(top_100, 1):
        results.append(ScoredCandidate(
            candidate_id=s["candidate_id"],
            score=s["rounded_score"],
            rank=rank_idx,
            reasoning=s.get("reasoning", ""),
        ))

    return results


def verify_monotonic(results: list[ScoredCandidate]) -> bool:
    for i in range(len(results) - 1):
        if results[i].score < results[i + 1].score:
            return False
        if results[i].score == results[i + 1].score:
            if results[i].candidate_id > results[i + 1].candidate_id:
                return False
    return True
