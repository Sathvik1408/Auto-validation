"""Preprocessing: keyword sets, regex patterns, text normalization."""

import re
from datetime import date, datetime
from typing import Any

TODAY = date(2026, 6, 27)

CORE_AI_SKILLS = frozenset({
    "python", "machine learning", "deep learning", "nlp", "natural language processing",
    "llm", "large language model", "llms", "large language models",
    "embeddings", "embedding", "vector database", "vector databases",
    "retrieval", "ranking", "search", "information retrieval",
    "faiss", "pinecone", "milvus", "qdrant", "weaviate",
    "opensearch", "elasticsearch",
    "fine-tuning", "fine tuning", "fine-tune", "finetuning",
    "fine-tuning llms", "llm fine-tuning",
    "transformers", "hugging face", "huggingface",
    "pytorch", "tensorflow", "keras",
    "recommendation systems", "recommendation", "recsys",
    "rag", "retrieval augmented generation",
    "prompt engineering", "prompt engineering",
    "mlops", "ml ops", "ml infrastructure",
    "neural networks", "neural network",
    "xgboost", "lightgbm", "catboost",
    "computer vision", "cv",
    "speech recognition", "text to speech", "tts", "asr",
    "image classification", "object detection",
    "gans", "gan",
    "cnn", "rnn", "lstm", "transformer",
    "attention mechanism", "self-attention",
    "reinforcement learning", "rl",
    "data pipelines", "data pipeline",
    "feature engineering", "feature engineering",
    "statistical modeling", "statistics",
    "bayesian", "regression", "classification", "clustering",
    "a/b testing", "ab testing", "experimentation",
    "ndcg", "map", "mrr", "precision", "recall",
    "semantic search", "dense retrieval", "sparse retrieval",
    "bm25", "tf-idf", "tfidf",
    "kubeflow", "mlflow", "weights & biases", "wandb",
    "spark", "pyspark",
    "docker", "kubernetes", "k8s",
    "aws", "gcp", "azure",
    "airflow", "apache airflow",
    "postgresql", "postgres", "mysql", "mongodb", "redis",
    "fastapi", "flask", "django",
    "rest apis", "rest api", "grpc",
    "graphql", "sql",
    "openai", "anthropic", "gemini",
    "langchain", "llamaindex", "llama index",
    "stable diffusion", "diffusion models",
    "hugging face transformers", "hf transformers",
    "loqlora", "qlora", "peft",
    "onnx", "tensorrt", "triton",
})

SECONDARY_AI_SKILLS = frozenset({
    "pytorch", "tensorflow", "keras", "jax",
    "scikit-learn", "sklearn", "scipy", "numpy", "pandas",
    "opencv", "yolo", "yolov",
    "bert", "gpt", "llama", "mistral", "gemma",
    "text classification", "named entity recognition", "ner",
    "sentiment analysis", "topic modeling",
    "anomaly detection", "time series",
    "data science", "data analysis",
    "kaggle", "kaggle competitions",
})

NON_TECH_TITLES = frozenset({
    "marketing manager", "marketing", "marketing lead", "marketing director",
    "content writer", "content marketing", "copywriter",
    "hr manager", "human resources", "recruiter", "talent acquisition",
    "accountant", "accounting", "finance manager", "financial analyst",
    "civil engineer", "mechanical engineer", "electrical engineer",
    "sales executive", "sales manager", "sales", "business development",
    "customer support", "customer service", "customer success",
    "operations manager", "operations",
    "project manager", "program manager", "scrum master",
    "business analyst", "business development",
    "graphic designer", "ui designer", "ux designer",
    "quality assurance", "qa engineer", "test engineer",
    "technical writer",
})

HIGH_RELEVANCE_TITLES = frozenset({
    "ai engineer", "ai/ ml engineer", "ai ml engineer",
    "ml engineer", "machine learning engineer", "machine learning",
    "data scientist", "data science",
    "nlp engineer", "nlp", "natural language processing",
    "search engineer", "search", "retrieval engineer",
    "recommendation engineer", "recommendation systems",
    "research engineer", "research scientist",
    "software engineer", "software developer", "backend engineer",
    "full stack engineer", "fullstack engineer", "full-stack engineer",
    "data engineer", "analytics engineer",
    "computer vision engineer",
    "deep learning engineer",
    "mlops engineer", "ml engineer",
    "platform engineer", "infrastructure engineer",
    "senior software engineer", "staff engineer",
    "tech lead", "technical lead",
    "founder", "co-founder", "cto",
})

MEDIUM_RELEVANCE_TITLES = frozenset({
    "frontend engineer", "mobile developer", "android developer", "ios developer",
    "devops engineer", "site reliability engineer", "sre",
    "cloud engineer", "systems engineer",
    "database administrator", "dba",
})

TEMPLATE_SUMMARY_PATTERNS = [
    re.compile(r"spent my career in marketing manager roles", re.IGNORECASE),
    re.compile(r"my professional background is in marketing manager", re.IGNORECASE),
    re.compile(r"my professional background is in marketing", re.IGNORECASE),
    re.compile(r"marketing manager.*I've built and led teams", re.IGNORECASE),
    re.compile(r"curious about how AI tools could augment my work", re.IGNORECASE),
    re.compile(r"I've experimented with ChatGPT and a few other tools", re.IGNORECASE),
    re.compile(r"open to roles where I can apply my domain expertise alongside emerging AI", re.IGNORECASE),
    re.compile(r"marketing manager with substantial experience", re.IGNORECASE),
    re.compile(r"I'm a marketing manager", re.IGNORECASE),
]

SKILL_NAME_MAP = {
    "python": "python", "python3": "python", "python programming": "python",
    "pytorch": "pytorch", "py-torch": "pytorch",
    "tensorflow": "tensorflow", "tf": "tensorflow",
    "keras": "keras",
    "nlp": "nlp", "natural language processing": "nlp",
    "llm": "llm", "llms": "llm", "large language model": "llm", "large language models": "llm",
    "fine-tuning llms": "llm",
    "embeddings": "embeddings", "embedding": "embeddings", "text embeddings": "embeddings",
    "vector database": "vector databases", "vector databases": "vector databases",
    "vector db": "vector databases", "vector-db": "vector databases",
    "faiss": "faiss", "pinecone": "pinecone", "milvus": "milvus",
    "qdrant": "qdrant", "weaviate": "weaviate",
    "elasticsearch": "elasticsearch", "opensearch": "opensearch",
    "retrieval": "retrieval", "information retrieval": "retrieval",
    "ranking": "ranking",
    "search": "search", "semantic search": "search",
    "rag": "rag", "retrieval augmented generation": "rag",
    "fine-tuning": "fine-tuning", "fine tuning": "fine-tuning",
    "fine-tune": "fine-tuning", "finetuning": "fine-tuning",
    "fine-tuning llms": "fine-tuning",
    "transformers": "transformers", "hugging face transformers": "transformers",
    "huggingface": "transformers", "hugging face": "transformers",
    "hf transformers": "transformers",
    "mlops": "mlops", "ml ops": "mlops",
    "deep learning": "deep learning",
    "machine learning": "machine learning", "ml": "machine learning",
    "neural networks": "neural networks", "neural network": "neural networks",
    "recommendation systems": "recommendation systems", "recsys": "recommendation systems",
    "recommendation": "recommendation systems",
    "computer vision": "computer vision", "cv": "computer vision",
    "image classification": "image classification",
    "object detection": "object detection",
    "speech recognition": "speech recognition",
    "text to speech": "text to speech", "tts": "text to speech",
    "gans": "gans", "gan": "gans",
    "cnn": "cnn", "rnn": "rnn", "lstm": "lstm",
    "xgboost": "xgboost", "lightgbm": "lightgbm",
    "prompt engineering": "prompt engineering",
    "kubeflow": "kubeflow", "mlflow": "mlflow",
    "weights & biases": "weights & biases", "wandb": "weights & biases",
    "docker": "docker", "kubernetes": "kubernetes", "k8s": "kubernetes",
    "aws": "aws", "gcp": "gcp", "azure": "azure",
    "airflow": "airflow", "apache airflow": "airflow",
    "spark": "spark", "pyspark": "spark",
    "fastapi": "fastapi", "flask": "flask", "django": "django",
    "sql": "sql", "postgresql": "postgresql", "postgres": "postgresql",
    "mongodb": "mongodb", "redis": "redis",
    "java": "java", "javascript": "javascript", "typescript": "typescript",
    "go": "go", "rust": "rust", "c++": "c++", "scala": "scala",
    "openai": "openai", "anthropic": "anthropic",
    "langchain": "langchain", "llamaindex": "llamaindex",
    "bert": "bert", "gpt": "gpt", "llama": "llama",
    "bm25": "bm25", "tfidf": "tfidf", "tf-idf": "tfidf",
    "onnx": "onnx", "tensorrt": "tensorrt",
    "loqlora": "loqlora", "qlora": "qlora", "peft": "peft",
    "kaggle": "kaggle",
    "data pipelines": "data pipelines", "data pipeline": "data pipelines",
    "feature engineering": "feature engineering",
    "statistical modeling": "statistical modeling", "statistics": "statistical modeling",
    "ab testing": "a/b testing", "a/b testing": "a/b testing",
    "ndcg": "ndcg", "map": "map", "mrr": "mrr",
}

PROFICIENCY_WEIGHTS = {
    "expert": 1.0,
    "advanced": 0.8,
    "intermediate": 0.5,
    "beginner": 0.25,
}


def normalize_skill_name(name: str) -> str:
    return SKILL_NAME_MAP.get(name.lower().strip(), name.lower().strip())


def is_template_summary(summary: str) -> bool:
    return any(p.search(summary) for p in TEMPLATE_SUMMARY_PATTERNS)


def parse_date(date_str: str) -> date | None:
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def days_since(date_str: str) -> float | None:
    d = parse_date(date_str)
    if d is None:
        return None
    return (TODAY - d).days


def extract_text_blob(candidate: dict) -> str:
    parts = []
    profile = candidate.get("profile", {})
    parts.append(profile.get("headline", ""))
    parts.append(profile.get("summary", ""))
    for ch in candidate.get("career_history", []):
        parts.append(ch.get("description", ""))
        parts.append(ch.get("title", ""))
    for skill in candidate.get("skills", []):
        parts.append(skill.get("name", ""))
    return " ".join(parts).lower()


def get_all_titles(candidate: dict) -> list[str]:
    titles = []
    profile = candidate.get("profile", {})
    ct = profile.get("current_title", "")
    if ct:
        titles.append(ct)
    for ch in candidate.get("career_history", []):
        t = ch.get("title", "")
        if t and t not in titles:
            titles.append(t)
    return titles


def get_all_descriptions(candidate: dict) -> str:
    parts = []
    for ch in candidate.get("career_history", []):
        parts.append(ch.get("description", ""))
    return " ".join(parts).lower()
