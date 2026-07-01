"""Semantic similarity: sentence-transformers with TF-IDF fallback."""

import math
import re
from collections import Counter
from typing import Optional


def tokenize(text: str) -> list:
    return re.findall(r"[a-z0-9]+", text.lower())


class TFIDFSemanticModel:
    """TF-IDF cosine similarity as fallback when sentence-transformers unavailable."""

    def __init__(self):
        self.idf = {}
        self.doc_count = 0
        self.doc_vectors = {}

    def fit(self, texts: list[str], doc_ids: list[str]):
        self.doc_count = len(texts)
        df = Counter()
        tokenized = []

        for text in texts:
            tokens = list(set(tokenize(text)))
            tokenized.append(tokens)
            for t in tokens:
                df[t] += 1

        self.idf = {t: math.log((self.doc_count + 1) / (c + 1)) + 1 for t, c in df.items()}

        for doc_id, tokens in zip(doc_ids, tokenized):
            tf = Counter(tokens)
            doc_len = len(tokens) if tokens else 1
            vec = {}
            for t in set(tokens):
                vec[t] = (tf[t] / doc_len) * self.idf.get(t, 1.0)
            self.doc_vectors[doc_id] = vec

    def query(self, query_text: str, top_k: int = 2000) -> list[tuple[str, float]]:
        tokens = list(set(tokenize(query_text)))
        tf = Counter(tokens)
        doc_len = len(tokens) if tokens else 1
        q_vec = {}
        for t in set(tokens):
            q_vec[t] = (tf[t] / doc_len) * self.idf.get(t, 1.0)

        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scores = []
        for doc_id, d_vec in self.doc_vectors.items():
            dot = sum(q_vec.get(t, 0) * d_vec.get(t, 0) for t in q_vec)
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
            sim = dot / (q_norm * d_norm)
            scores.append((doc_id, sim))

        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]


class SemanticSimilarityEngine:
    """Wrapper that tries sentence-transformers, falls back to TF-IDF."""

    def __init__(self):
        self.model = None
        self.backend = "tfidf"
        self._tfidf = None
        self._jd_embedding = None
        self._doc_embeddings = {}

    def _try_load_st(self) -> bool:
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self.backend = "sentence-transformers"
            return True
        except Exception:
            return False

    def initialize(self, candidates: list[dict], jd_text: str):
        """Initialize engine: encode JD and candidates."""
        loaded = self._try_load_st()

        if loaded:
            print("  Using sentence-transformers for semantic similarity", flush=True)
            self._jd_embedding = self.model.encode(jd_text, normalize_embeddings=True)

            texts = []
            ids = []
            for cand in candidates:
                text = self._build_text(cand)
                texts.append(text)
                ids.append(cand["candidate_id"])

            embeddings = self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
            for doc_id, emb in zip(ids, embeddings):
                self._doc_embeddings[doc_id] = emb
        else:
            print("  Using TF-IDF fallback for semantic similarity", flush=True)
            self._tfidf = TFIDFSemanticModel()
            texts = []
            ids = []
            for cand in candidates:
                texts.append(self._build_text(cand))
                ids.append(cand["candidate_id"])
            self._tfidf.fit(texts, ids)

    def get_scores(self, candidates: list[dict], jd_text: str) -> dict:
        """Get semantic similarity scores for candidates."""
        scores = {}

        if self.backend == "sentence-transformers":
            import numpy as np
            cand_texts = [self._build_text(c) for c in candidates]
            cand_ids = [c["candidate_id"] for c in candidates]

            cand_embs = self.model.encode(cand_texts, normalize_embeddings=True, show_progress_bar=False)
            similarities = np.dot(cand_embs, self._jd_embedding)

            for doc_id, sim in zip(cand_ids, similarities):
                scores[doc_id] = float(max(0.0, min(1.0, sim)))
        else:
            if self._tfidf is None:
                self._tfidf = TFIDFSemanticModel()
                texts = []
                ids = []
                for cand in candidates:
                    texts.append(self._build_text(cand))
                    ids.append(cand["candidate_id"])
                self._tfidf.fit(texts, ids)

            tfidf_results = self._tfidf.query(jd_text, top_k=len(candidates) + 1)
            id_to_sim = {doc_id: sim for doc_id, sim in tfidf_results}

            for cand in candidates:
                cid = cand["candidate_id"]
                scores[cid] = max(0.0, min(1.0, id_to_sim.get(cid, 0.0)))

        return scores

    def _build_text(self, candidate: dict) -> str:
        parts = []
        profile = candidate.get("profile", {})
        parts.append(profile.get("headline", ""))
        parts.append(profile.get("summary", ""))
        for ch in candidate.get("career_history", []):
            parts.append(ch.get("description", ""))
        for skill in candidate.get("skills", []):
            parts.append(skill.get("name", ""))
        return " ".join(parts)


def build_jd_text_for_semantic(jd_keywords: dict) -> str:
    """Build JD text for semantic similarity computation."""
    parts = []
    parts.extend(jd_keywords.get("required", []))
    parts.extend(jd_keywords.get("preferred", []))

    parts.append("senior ai engineer ml engineer machine learning")
    parts.append("embeddings retrieval ranking vector database")
    parts.append("production ml systems python pytorch transformers")
    parts.append("llm fine-tuning evaluation metrics ndcg mrr")
    parts.append("search recommendation systems rag retrieval augmented generation")
    parts.append("5 to 9 years experience senior level")

    return " ".join(parts)
