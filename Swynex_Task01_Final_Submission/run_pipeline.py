"""Run the full pipeline on the preserved original input."""
import json
from pathlib import Path
import customer_history as ch

ROOT = Path(__file__).parent
summary = ch.run(ROOT / "original_inputs" / "practice-data.csv", ROOT / "outputs")
print(json.dumps(summary, indent=2))
