import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from churn_intelligence.pipeline import run_training_pipeline


if __name__ == "__main__":
    metrics = run_training_pipeline()
    print("Training complete")
    for name, value in metrics.items():
        print(f"{name}: {value}")
