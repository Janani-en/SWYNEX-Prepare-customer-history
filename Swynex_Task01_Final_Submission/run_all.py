"""Run everything and write logs/execution_log.txt (timestamped, with versions and exit codes).
Usage: python run_all.py"""
import datetime as dt
import platform
import subprocess
import sys
from pathlib import Path

import pandas
import sklearn

ROOT = Path(__file__).parent
(ROOT / "logs").mkdir(exist_ok=True)
log = [f"Execution log  {dt.datetime.now().isoformat(timespec='seconds')}",
       f"python={platform.python_version()} pandas={pandas.__version__} scikit-learn={sklearn.__version__} os={platform.system()}", ""]
failed = False
for script in ["run_pipeline.py", "run_validation.py", "run_mutation_check.py"]:
    r = subprocess.run([sys.executable, script], cwd=ROOT, capture_output=True, text=True)
    log += [f"$ python {script}   -> exit code {r.returncode}", r.stdout.rstrip(), r.stderr.rstrip(), ""]
    failed |= r.returncode != 0
log.append("ALL SCRIPTS SUCCEEDED" if not failed else "A SCRIPT FAILED")
(ROOT / "logs" / "execution_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))
raise SystemExit(1 if failed else 0)
