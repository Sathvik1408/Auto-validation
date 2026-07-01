"""Learning-to-rank module: LightGBM ranker with pseudo-label generation."""

import numpy as np
from typing import Optional

try:
    import lightgbm as lgb
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False


FEATURE_NAMES = [
    "skill_score", "experience_score", "role_score", "signal_score",
    "semantic_score", "trap_penalty", "yoe", "n_core_skills",
    "response_rate", "github_score", "notice_period", "recency_days",
    "open_to_work", "is_nontech_title", "is_high_title",
]


def generate_pseudo_labels(candidates: list[dict], features_list: list[dict],
                           jd_keywords: dict) -> list[float]:
    """Generate pseudo-relevance labels based on multi-signal heuristic."""
    labels = []
    required = jd_keywords.get("required", set())
    exp_range = jd_keywords.get("experience_range", [5, 9])

    for cand, feat in zip(candidates, features_list):
        label = 0.0

        skill_s = feat.get("skill_score", 0)
        role_s = feat.get("role_score", 0)
        exp_s = feat.get("experience_score", 0)
        trap_p = feat.get("trap_penalty", 0)
        signal_s = feat.get("signal_score", 0)

        label += skill_s * 0.30
        label += role_s * 0.25
        label += exp_s * 0.15
        label += signal_s * 0.15
        label -= trap_p * 0.15

        yoe = cand.get("profile", {}).get("years_of_experience", 0)
        if exp_range[0] <= yoe <= exp_range[1]:
            label += 0.10

        profile = cand.get("profile", {})
        title = profile.get("current_title", "").lower()
        is_nontech = any(nt in title for nt in [
            "marketing", "hr", "accountant", "civil engineer",
            "sales", "operations", "customer support", "graphic designer",
        ])
        if is_nontech:
            label -= 0.20

        labels.append(max(0.0, min(1.0, label)))

    return labels


def _prepare_features(candidates: list[dict], features_list: list[dict]) -> np.ndarray:
    """Convert candidate features to numpy array for LTR model."""
    rows = []
    for cand, feat in zip(candidates, features_list):
        profile = cand.get("profile", {})
        signals = cand.get("redrob_signals", {})

        yoe = profile.get("years_of_experience", 0)
        title = profile.get("current_title", "").lower()
        is_nontech = any(nt in title for nt in [
            "marketing", "hr", "accountant", "civil engineer",
            "sales", "operations", "customer support", "graphic designer",
        ])
        is_high = any(ht in title for ht in [
            "ai engineer", "ml engineer", "machine learning",
            "data scientist", "search engineer", "software engineer",
        ])

        skills = cand.get("skills", [])
        n_core = sum(1 for s in skills if s.get("name", "").lower() in {
            "python", "pytorch", "tensorflow", "nlp", "llm", "embeddings",
            "faiss", "pinecone", "milvus", "qdrant", "transformers",
            "machine learning", "deep learning", "rag",
        })

        from .preprocess import days_since
        last_active = signals.get("last_active_date", "")
        days = days_since(last_active)
        recency = days if days is not None else 365

        row = [
            feat.get("skill_score", 0),
            feat.get("experience_score", 0),
            feat.get("role_score", 0),
            feat.get("signal_score", 0),
            feat.get("semantic_score", 0),
            feat.get("trap_penalty", 0),
            yoe / 20.0,
            n_core / 10.0,
            signals.get("recruiter_response_rate", 0),
            max(0, signals.get("github_activity_score", 0)) / 100.0,
            signals.get("notice_period_days", 90) / 180.0,
            min(recency / 365.0, 1.0),
            1.0 if signals.get("open_to_work_flag", False) else 0.0,
            1.0 if is_nontech else 0.0,
            1.0 if is_high else 0.0,
        ]
        rows.append(row)

    return np.array(rows, dtype=np.float32)


class LTRModel:
    """Learning-to-rank model using LightGBM or XGBoost."""

    def __init__(self, backend: str = "lightgbm"):
        self.backend = backend
        self.model = None
        self.is_fitted = False

    def fit(self, candidates: list[dict], features_list: list[dict],
            jd_keywords: dict) -> "LTRModel":
        """Fit LTR model with pseudo-labels."""
        if not HAS_LGBM and not HAS_XGB:
            print("  LTR: No LGBM/XGB available, skipping model training", flush=True)
            return self

        labels = generate_pseudo_labels(candidates, features_list, jd_keywords)
        X = _prepare_features(candidates, features_list)
        y = np.array(labels, dtype=np.float32)

        high_conf_pos = y >= 0.7
        high_conf_neg = y <= 0.2
        mask = high_conf_pos | high_conf_neg

        if mask.sum() < 20:
            print("  LTR: Not enough high-confidence samples for training", flush=True)
            return self

        X_train = X[mask]
        y_train = y[mask]

        if self.backend == "lightgbm" and HAS_LGBM:
            self._fit_lgbm(X_train, y_train)
        elif HAS_XGB:
            self.backend = "xgboost"
            self._fit_xgb(X_train, y_train)
        elif HAS_LGBM:
            self.backend = "lightgbm"
            self._fit_lgbm(X_train, y_train)
        else:
            print("  LTR: No compatible backend found", flush=True)
            return self

        self.is_fitted = True
        print(f"  LTR: Trained {self.backend} model on {len(X_train)} samples", flush=True)
        return self

    def _fit_lgbm(self, X, y):
        train_data = lgb.Dataset(X, label=y)
        params = {
            "objective": "regression",
            "metric": "mse",
            "num_leaves": 31,
            "learning_rate": 0.1,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "n_estimators": 100,
        }
        self.model = lgb.LGBMRegressor(**params)
        self.model.fit(X, y)

    def _fit_xgb(self, X, y):
        dtrain = xgb.DMatrix(X, label=y)
        params = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "max_depth": 6,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "verbosity": 0,
        }
        self.model = xgb.train(params, dtrain, num_boost_round=100)

    def predict(self, candidates: list[dict], features_list: list[dict]) -> list[float]:
        """Predict scores for candidates."""
        if not self.is_fitted:
            return [0.0] * len(candidates)

        X = _prepare_features(candidates, features_list)

        if self.backend == "lightgbm":
            preds = self.model.predict(X)
        else:
            dtest = xgb.DMatrix(X)
            preds = self.model.predict(dtest)

        return [float(max(0.0, min(1.0, p))) for p in preds]
