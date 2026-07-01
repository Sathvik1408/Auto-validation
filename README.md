# Redrob AI Candidate Ranking System

Two-stage pipeline for ranking 100K candidates against job descriptions.

## Architecture

```
100K Candidates → Stage 1: BM25 Recall (2K) → Stage 2: Precision Scoring → Top 100
```

### Stage 1: BM25 Recall
- Builds BM25 index over all 100K candidates
- Retrieves top-K (default 2000) candidates matching JD keywords
- Keyword boost for AI/ML-specific terms

### Stage 2: Precision Scoring
- **Skill Match** (0.30): Core AI skills, proficiency, endorsements, JD keyword match
- **Semantic Similarity** (0.20): TF-IDF cosine similarity (or sentence-transformers)
- **Experience** (0.15): YoE fit, AI role ratio, education
- **Role Relevance** (0.15): Title hierarchy, career trajectory, industry
- **Engagement Signals** (0.20): Open-to-work, response rate, recency, GitHub
- **Trap Penalty** (-0.5 max): Honeypots, keyword stuffers, template summaries

### Additional Components
- **JD Parser**: Extracts structured requirements from job descriptions
- **Trap Detection**: Identifies suspicious profiles (honeypots, keyword stuffers)
- **LTR Model**: Optional LightGBM/XGBoost learning-to-rank with pseudo-labels
- **Reasoning Generator**: 1-2 sentence explanations per candidate

## Usage

```bash
# Run the full pipeline
python src/main.py --input candidates.jsonl --output outputs/submission.csv --jd job_description.docx

# Run without LTR (faster)
python src/main.py --input candidates.jsonl --output outputs/submission.csv --jd job_description.docx --no-ltr

# Run unit tests
python tests/test_pipeline.py

# Run ablation study
python src/ablation.py

# Launch Streamlit demo
streamlit run app/streamlit_app.py
```

## Module Structure

```
src/
├── main.py              # CLI entry point
├── loader.py            # Streaming JSONL reader
├── preprocess.py        # Keyword sets, regex, normalization
├── jd_parser.py         # Job description parser
├── retrieval.py         # BM25 index and candidate retrieval
├── semantic_similarity.py # TF-IDF / sentence-transformers
├── feature_engineering.py # Skill, experience, role, signal scoring
├── trap_detection.py    # Honeypot and keyword stuffer detection
├── scorer.py            # Weighted scoring formula
├── ltr_model.py         # Learning-to-rank (LightGBM/XGBoost)
├── reasoning.py         # Candidate explanation generator
├── ranker.py            # Sorting, tie-breaking, top-100 extraction
├── submit.py            # CSV writer and validation runner
└── profiler.py          # Timing and memory profiling

app/
└── streamlit_app.py     # Interactive demo

tests/
└── test_pipeline.py     # Unit tests (29 tests)
```

## Validation

Output CSV format:
- Header: `candidate_id,rank,score,reasoning`
- Exactly 100 rows
- Ranks 1-100 unique
- Scores monotonically non-increasing
- Tie-breaking by `candidate_id` ascending

## Performance

- **Runtime**: ~200s (under 5min limit)
- **Memory**: ~1.9GB peak (under 16GB limit)
- **Stage 1 BM25**: 100K → 2K candidates
- **Stage 2 scoring**: 2K candidates with full features

## Ablation Results

| Configuration     | Avg Score | Min    | Max    |
|-------------------|-----------|--------|--------|
| Baseline          | 0.7079    | 0.6880 | 0.7440 |
| + Trap Detection  | 0.7079    | 0.6880 | 0.7440 |
| + JD Keywords     | 0.7096    | 0.6916 | 0.7440 |
| + Semantic (TF-IDF)| 0.7508   | 0.7229 | 0.8148 |

Semantic similarity provides the largest improvement (+5.9%).
