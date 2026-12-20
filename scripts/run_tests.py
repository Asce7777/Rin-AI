r"""Run isolated offline tests inside this checkout; keep artifacts on failure.

  .venv\Scripts\python.exe scripts\run_tests.py
  .venv\Scripts\python.exe scripts\run_tests.py tests/test_microphone.py -q

Uses a unique workspace temp directory so concurrent runs do not collide with
Windows' shared pytest temp/cache permissions. Successful scratch data is removed.
"""
from __future__ import annotations

from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if any(arg == "--basetemp" or arg.startswith("--basetemp=") for arg in args):
        print("This runner supplies an isolated --basetemp. Use python -m pytest for a custom path.", file=sys.stderr)
        return 2
    scratch_root = ROOT / ".test_runs"
    scratch_root.mkdir(exist_ok=True)
    # Refuse redirected scratch roots before creating or removing anything there.
    if not scratch_root.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Test scratch directory must stay inside this checkout")
    scratch = Path(tempfile.mkdtemp(prefix="check-", dir=scratch_root)).resolve()
    env = os.environ.copy()
    env.update(TMP=str(scratch), TEMP=str(scratch), TMPDIR=str(scratch), PYTHON_DOTENV_DISABLED="1")
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider",
               f"--basetemp={scratch / 'fixtures'}", *(args or ["-q", "--tb=short"])]
    print("Running isolated offline tests. Failure artifacts:", scratch, flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env)
    if result.returncode == 0:
        # This is only the freshly-created run directory, never an existing run.
        if scratch.parent != scratch_root.resolve() or not scratch.is_relative_to(ROOT.resolve()):
            raise ValueError("Refusing to clean a path outside test scratch space")
        try:
            shutil.rmtree(scratch)
        except OSError:
            print("Tests passed; Windows kept a scratch file open:", scratch)
    else:
        print("Test artifacts retained:", scratch)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
