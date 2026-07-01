"""CSV submission writer with auto-validation."""

import csv
import subprocess
import sys
from pathlib import Path
from .ranker import ScoredCandidate


def write_submission(results: list[ScoredCandidate], output_path: str) -> bool:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for r in results:
            writer.writerow([r.candidate_id, r.rank, f"{r.score:.4f}", r.reasoning])

    print(f"Submission written to {path} ({len(results)} rows)", file=sys.stderr)
    return True


def run_validation(csv_path: str) -> bool:
    validator = Path(__file__).parent.parent / "validate_submission.py"
    if not validator.exists():
        validator = Path(csv_path).parent.parent / "validate_submission.py"
    if not validator.exists():
        print("Warning: validate_submission.py not found, skipping validation", file=sys.stderr)
        return True

    result = subprocess.run(
        [sys.executable, str(validator), csv_path],
        capture_output=True, text=True
    )

    if result.returncode == 0:
        print(f"Validation PASSED: {result.stdout.strip()}", file=sys.stderr)
        return True
    else:
        print(f"Validation FAILED:\n{result.stdout}\n{result.stderr}", file=sys.stderr)
        return False
