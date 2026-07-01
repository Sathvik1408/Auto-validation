"""BM25 + keyword retrieval for Stage 1 recall (100K -> top-K candidates)."""

import math
import re
from collections import Counter, defaultdict
from typing import Optional

from .preprocess import (
    CORE_AI_SKILLS, SECONDARY_AI_SKILLS, HIGH_RELEVANCE_TITLES,
    NON_TECH_TITLES, normalize_skill_name,
)


def tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9#+.]+", text.lower())


class BM25Index:
    """Lightweight BM25 index for candidate retrieval."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_count = 0
        self.avg_doc_len = 0.0
        self.doc_lens = []
        self.doc_freqs = defaultdict(int)
        self.tf = []
        self.doc_ids = []
        self.total_terms = 0

    def _compute_tf(self, tokens: list) -> dict:
        tf = Counter(tokens)
        doc_len = len(tokens)
        normalized = {}
        for term, count in tf.items():
            normalized[term] = count / (count + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len))
        return normalized

    def build(self, documents: list[tuple[str, str]]):
        """Build index from (doc_id, text) pairs."""
        tokenized = []
        self.doc_count = len(documents)

        for doc_id, text in documents:
            tokens = tokenize(text)
            tokenized.append((doc_id, tokens))
            self.doc_ids.append(doc_id)

        total_len = sum(len(t) for _, t in tokenized)
        self.avg_doc_len = total_len / max(self.doc_count, 1)

        for doc_id, tokens in tokenized:
            self.doc_lens.append(len(tokens))
            tf = Counter(tokens)
            self.tf.append(tf)
            seen = set()
            for term in tf:
                if term not in seen:
                    self.doc_freqs[term] += 1
                    seen.add(term)

    def search(self, query: str, top_k: int = 2000) -> list[tuple[str, float]]:
        """Search index and return top-K (doc_id, score) pairs."""
        query_tokens = tokenize(query)
        scores = {}

        for term in set(query_tokens):
            if term not in self.doc_freqs:
                continue
            df = self.doc_freqs[term]
            idf = math.log((self.doc_count - df + 0.5) / (df + 0.5) + 1.0)

            for i in range(self.doc_count):
                if term in self.tf[i]:
                    tf_val = self.tf[i][term]
                    doc_len = self.doc_lens[i]
                    numerator = tf_val * (self.k1 + 1)
                    denominator = tf_val + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len)
                    score = idf * numerator / denominator
                    doc_id = self.doc_ids[i]
                    scores[doc_id] = scores.get(doc_id, 0.0) + score

        sorted_results = sorted(scores.items(), key=lambda x: -x[1])
        return sorted_results[:top_k]


def build_candidate_text(candidate: dict) -> str:
    """Build searchable text from candidate profile."""
    parts = []
    profile = candidate.get("profile", {})

    parts.append(profile.get("headline", ""))
    parts.append(profile.get("summary", ""))
    parts.append(profile.get("current_title", ""))

    for ch in candidate.get("career_history", []):
        parts.append(ch.get("title", ""))
        parts.append(ch.get("description", ""))

    for skill in candidate.get("skills", []):
        name = skill.get("name", "")
        parts.append(name)
        parts.append(name.lower())

    for edu in candidate.get("education", []):
        parts.append(edu.get("field_of_study", ""))
        parts.append(edu.get("degree", ""))

    return " ".join(parts).lower()


def build_jd_text(jd_keywords: dict) -> str:
    """Build query text from parsed JD keywords."""
    parts = []
    parts.extend(jd_keywords.get("required", []))
    parts.extend(jd_keywords.get("preferred", []))

    ai_specific = [
        "python", "machine learning", "deep learning", "nlp", "llm",
        "embeddings", "retrieval", "ranking", "search", "vector database",
        "faiss", "pinecone", "milvus", "qdrant", "weaviate",
        "elasticsearch", "opensearch",
        "fine-tuning", "fine tuning", "transformers",
        "recommendation systems", "rag", "retrieval augmented generation",
        "mlops", "production ml", "evaluation metrics",
        "ndcg", "mrr", "map", "bm25",
        "ai engineer", "ml engineer", "machine learning engineer",
        "data scientist", "search engineer", "backend engineer",
        "senior software engineer",
    ]
    parts.extend(ai_specific)

    exp_range = jd_keywords.get("experience_range", [5, 9])
    parts.append(f"years experience {exp_range[0]} to {exp_range[1]}")

    return " ".join(parts)


def retrieve_candidates(
    candidates: list[dict],
    jd_keywords: dict,
    top_k: int = 2000,
    boost_keywords: Optional[set] = None,
) -> list[dict]:
    """Stage 1: Fast BM25 retrieval to get top-K candidates."""
    print(f"  Building BM25 index over {len(candidates)} candidates...", flush=True)

    docs = []
    for cand in candidates:
        text = build_candidate_text(cand)
        docs.append((cand["candidate_id"], text))

    index = BM25Index()
    index.build(docs)

    query = build_jd_text(jd_keywords)
    results = index.search(query, top_k=top_k * 2)

    candidate_map = {c["candidate_id"]: c for c in candidates}
    shortlisted = []
    seen = set()
    for doc_id, score in results:
        if doc_id in candidate_map and doc_id not in seen:
            seen.add(doc_id)
            shortlisted.append(candidate_map[doc_id])
            if len(shortlisted) >= top_k:
                break

    print(f"  BM25 retrieval: {len(candidates)} -> {len(shortlisted)} candidates", flush=True)

    keyword_boost = set()
    required = jd_keywords.get("required", set())
    preferred = jd_keywords.get("preferred", set())
    keyword_boost = required | preferred

    if keyword_boost:
        boosted = []
        for cand in shortlisted:
            text = build_candidate_text(cand)
            boost_score = sum(1 for kw in keyword_boost if kw in text)
            boosted.append((boost_score, cand))
        boosted.sort(key=lambda x: -x[0])
        top_boosted = [c for _, c in boosted[:top_k]]
        remaining = [c for _, c in boosted[top_k:]]

        if len(top_boosted) < top_k:
            n_extra = min(top_k - len(top_boosted), len(remaining))
            top_boosted.extend(remaining[:n_extra])

        shortlisted = top_boosted[:top_k]

    print(f"  Final shortlist: {len(shortlisted)} candidates", flush=True)
    return shortlisted
