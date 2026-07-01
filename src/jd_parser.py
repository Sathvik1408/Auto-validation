"""JD Parser: extract structured requirements from job description text."""

import re
import json
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class JobRequirements:
    required_skills: list = field(default_factory=list)
    preferred_skills: list = field(default_factory=list)
    disqualifiers: list = field(default_factory=list)
    experience_range: list = field(default_factory=lambda: [5, 9])
    experience_notes: str = ""
    location_constraints: list = field(default_factory=list)
    behavioral_preferences: list = field(default_factory=list)
    hidden_intent: list = field(default_factory=list)
    role_title: str = ""
    company: str = ""
    raw_text: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


SKILL_KEYWORDS = {
    "python": "python", "pytorch": "pytorch", "tensorflow": "tensorflow",
    "nlp": "nlp", "natural language processing": "nlp",
    "llm": "llm", "large language model": "llm", "llms": "llm",
    "embedding": "embeddings", "embeddings": "embeddings",
    "retrieval": "retrieval", "search": "search", "information retrieval": "retrieval",
    "ranking": "ranking", "ranker": "ranking",
    "vector database": "vector databases", "vector databases": "vector databases",
    "vector db": "vector databases",
    "faiss": "faiss", "pinecone": "pinecone", "milvus": "milvus",
    "qdrant": "qdrant", "weaviate": "weaviate",
    "elasticsearch": "elasticsearch", "opensearch": "opensearch",
    "fine-tuning": "fine-tuning", "fine tuning": "fine-tuning", "fine-tune": "fine-tuning",
    "fine-tuning llms": "fine-tuning", "llm fine-tuning": "fine-tuning",
    "transformers": "transformers", "hugging face": "transformers", "huggingface": "transformers",
    "mlops": "mlops", "ml ops": "mlops",
    "machine learning": "machine learning", "deep learning": "deep learning",
    "recommendation": "recommendation systems", "recommendation systems": "recommendation systems",
    "rag": "rag", "retrieval augmented generation": "rag",
    "xgboost": "xgboost", "lightgbm": "lightgbm",
    "lora": "lora", "qlora": "qlora", "peft": "peft",
    "prompt engineering": "prompt engineering",
    "evaluation": "evaluation", "ndcg": "ndcg", "mrr": "mrr", "map": "map",
    "a/b test": "a/b testing", "ab test": "a/b testing", "experimentation": "experimentation",
    "bm25": "bm25", "tf-idf": "tf-idf", "tfidf": "tf-idf",
    "docker": "docker", "kubernetes": "kubernetes",
    "aws": "aws", "gcp": "gcp", "azure": "azure",
    "spark": "spark", "pyspark": "spark",
    "airflow": "airflow",
    "postgresql": "postgresql", "redis": "redis",
    "fastapi": "fastapi", "flask": "flask", "django": "django",
    "sql": "sql",
    "production": "production systems", "production ml": "production ml",
    "evaluation metrics": "evaluation metrics",
    "openai": "openai", "anthropic": "anthropic",
    "bert": "bert", "gpt": "gpt", "llama": "llama",
    "sentence-transformers": "sentence-transformers", "sentence transformers": "sentence-transformers",
}

NON_TECH_TITLE_KEYWORDS = [
    "marketing", "hr", "human resources", "accountant", "accounting",
    "civil engineer", "mechanical engineer", "graphic designer",
    "content writer", "copywriter", "sales executive", "sales manager",
    "customer support", "customer service", "operations manager",
    "project manager", "program manager", "business analyst",
    "technical writer", "recruiter", "talent acquisition",
]

HIGH_RELEVANCE_TITLE_KEYWORDS = [
    "ai engineer", "ml engineer", "machine learning engineer",
    "data scientist", "nlp engineer", "search engineer",
    "recommendation engineer", "research engineer", "research scientist",
    "software engineer", "backend engineer", "full stack engineer",
    "data engineer", "deep learning engineer", "mlops engineer",
    "platform engineer", "infrastructure engineer",
    "senior software engineer", "staff engineer", "tech lead",
    "founder", "co-founder", "cto",
]


def parse_jd_from_text(text: str) -> JobRequirements:
    jd = JobRequirements(raw_text=text)
    text_lower = text.lower()

    jd.role_title = _extract_role_title(text)
    jd.company = _extract_company(text)

    jd.required_skills = _extract_skills(text_lower, required=True)
    jd.preferred_skills = _extract_skills(text_lower, required=False)
    jd.experience_range, jd.experience_notes = _extract_experience(text_lower)
    jd.disqualifiers = _extract_disqualifiers(text_lower)
    jd.location_constraints = _extract_location(text_lower)
    jd.behavioral_preferences = _extract_behavioral(text_lower)
    jd.hidden_intent = _infer_hidden_intent(text_lower)

    return jd


def _extract_role_title(text: str) -> str:
    patterns = [
        r"(?:role|position|title)[:\s]+(.+?)(?:\n|$)",
        r"(?:senior|lead|staff|principal)\s+(?:ai|ml|machine learning|software)\s+engineer",
        r"(?:ai|ml|machine learning)\s+engineer",
    ]
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(0).strip()
    return "Senior AI Engineer"


def _extract_company(text: str) -> str:
    m = re.search(r"(?:company|organization)[:\s]+(.+?)(?:\n|$)", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r"(?:at|for)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)", text)
    if m:
        return m.group(1).strip()
    return ""


def _extract_skills(text: str, required: bool = True) -> list:
    found = set()
    for keyword, normalized in SKILL_KEYWORDS.items():
        if keyword in text:
            found.add(normalized)

    if required:
        required_section = False
        for line in text.split("\n"):
            ll = line.lower()
            if any(w in ll for w in ["things you absolutely need", "must have", "required skills", "requirements"]):
                required_section = True
            elif any(w in ll for w in ["things we'd like", "nice to have", "preferred", "bonus"]):
                required_section = False

            if required_section:
                for keyword, normalized in SKILL_KEYWORDS.items():
                    if keyword in ll:
                        found.add(normalized)

    return sorted(found)


def _extract_experience(text: str) -> tuple:
    m = re.search(r"(\d+)\s*[–\-]\s*(\d+)\s*years?", text)
    if m:
        return [int(m.group(1)), int(m.group(2))], f"{m.group(1)}-{m.group(2)} years preferred"

    m = re.search(r"(?:at least|minimum)\s+(\d+)\s+years?", text)
    if m:
        lo = int(m.group(1))
        return [lo, lo + 4], f"Minimum {lo} years"

    m = re.search(r"(\d+)\+?\s*years?", text)
    if m:
        y = int(m.group(1))
        return [max(y - 1, 0), y + 2], f"~{y} years"

    return [5, 9], "5-9 years (default)"


def _extract_disqualifiers(text: str) -> list:
    disqualifiers = []
    if "pure research" in text or "research-only" in text:
        disqualifiers.append("pure research roles")
    if "consulting" in text and ("only" in text or "entire career" in text):
        disqualifiers.append("consulting-only careers")
    if "langchain" in text and ("only" in text or "just" in text):
        disqualifiers.append("LangChain-only experience")
    if "title-chasers" in text or "title chasers" in text:
        disqualifiers.append("title chasers")
    if "framework enthusiasts" in text or "framework enthusiast" in text:
        disqualifiers.append("framework enthusiasts")
    if "computer vision" in text and "without" in text and "nlp" in text:
        disqualifiers.append("CV-only without NLP exposure")
    if "non-technical roles" in text or "non technical roles" in text:
        disqualifiers.append("non-technical roles")
    return disqualifiers


def _extract_location(text: str) -> list:
    locations = []
    city_patterns = [
        r"(?:pune|noida|bangalore|bengaluru|hyderabad|mumbai|delhi|chennai|gurgaon|noida)",
    ]
    for p in city_patterns:
        matches = re.findall(p, text, re.IGNORECASE)
        locations.extend(matches)
    if "remote" in text:
        locations.append("remote")
    if "hybrid" in text:
        locations.append("hybrid")
    return list(set(locations))


def _extract_behavioral(text: str) -> list:
    prefs = []
    if "async" in text and "write" in text:
        prefs.append("async-first, written communication")
    if "move fast" in text:
        prefs.append("fast-paced")
    if "ship" in text and "suboptimal" in text:
        prefs.append("ship-first mindset")
    if "product" in text and "engineering" in text:
        prefs.append("product-engineering hybrid")
    if "open-source" in text:
        prefs.append("open-source contributions")
    if "evaluation" in text and ("ndcg" in text or "map" in text or "mrr" in text):
        prefs.append("evaluation metrics knowledge")
    return prefs


def _infer_hidden_intent(text: str) -> list:
    intent = []
    if "ship" in text and "week" in text:
        intent.append("values speed over perfection")
    if "real users" in text or "real user" in text:
        intent.append("needs production deployment experience")
    if "eval" in text and ("framework" in text or "infrastructure" in text):
        intent.append("needs evaluation framework expertise")
    if "mentor" in text:
        intent.append("will need to mentor junior engineers")
    if "founding team" in text or "from scratch" in text:
        intent.append("early-stage builder mentality required")
    if "suboptimal" in text and "learn" in text:
        intent.append("iterative improvement over upfront optimization")
    if "not many matches" in text or "narrow profile" in text:
        intent.append("expects low match rate, quality over quantity")
    return intent


def parse_jd_from_docx(filepath: str) -> JobRequirements:
    try:
        from docx import Document
        doc = Document(filepath)
        text = "\n".join([p.text for p in doc.paragraphs])
        return parse_jd_from_text(text)
    except ImportError:
        print("Warning: python-docx not installed. Cannot parse .docx files directly.", flush=True)
        return JobRequirements()
    except Exception as e:
        print(f"Warning: Failed to parse JD docx: {e}", flush=True)
        return JobRequirements()


def get_jd_keywords(jd: JobRequirements) -> dict:
    return {
        "required": set(jd.required_skills),
        "preferred": set(jd.preferred_skills),
        "all_wanted": set(jd.required_skills) | set(jd.preferred_skills),
        "disqualifiers": set(jd.disqualifiers),
        "experience_range": jd.experience_range,
    }
