"""Rerun the full analysis, compare artifacts, and record local verification."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import platform
import os
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
import numpy
import pandas
import scipy
import matplotlib

root = Path(__file__).resolve().parent
artifacts = [root / "Project_Notes.md"] + sorted((root / "outputs").glob("*.csv")) + [
    root / "outputs/results.json", root / "outputs/loss_distributions.png"]


def hashes():
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts}


before = hashes()
run = subprocess.run([sys.executable, "lda.py"], cwd=root, capture_output=True, text=True, check=True)
(root / "outputs/run.log").write_text(run.stdout + run.stderr)
after = hashes()
if before != after:
    raise AssertionError("Full rerun changed analysis artifacts")
tests = subprocess.run([sys.executable, "-m", "unittest", "-v"], cwd=root,
                       capture_output=True, text=True, check=True)
(root / "outputs/tests.log").write_text(tests.stdout + tests.stderr)
verification = dict(full_rerun_identical=True, tests_passed=True,
                    python=platform.python_version(), numpy=numpy.__version__,
                    pandas=pandas.__version__, scipy=scipy.__version__,
                    matplotlib=matplotlib.__version__, sha256=after)
(root / "outputs/verification.json").write_text(json.dumps(verification, indent=2) + "\n")
print(run.stdout)
print(tests.stdout + tests.stderr)
print("VERIFIED: full rerun produced identical analysis artifacts.")
