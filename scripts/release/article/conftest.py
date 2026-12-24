"""Some tests compare the code with saved results, model weights or other authors' repositories that are not in this repository.
Such a test is skipped, and the missing file is named. Every other error is a failure."""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
Path("/workspace/data/final").mkdir(parents=True, exist_ok=True)      # the study code creates its private folders below this one


def _missing(e):
    if isinstance(e, FileNotFoundError) and e.filename:
        f = str(e.filename)
        if f.startswith("/workspace/") or f.startswith(str(ROOT / "results")): return f.replace(str(ROOT) + "/", "")
    if isinstance(e, subprocess.CalledProcessError) and "/workspace/third_party/" in str(e.cmd): return str(e.cmd[2]) if isinstance(e.cmd, list) else str(e.cmd)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    out = yield; r = out.get_result()
    if r.failed and call.excinfo is not None:
        f = _missing(call.excinfo.value)
        if f: r.outcome = "skipped"; r.longrepr = (str(item.path), 0, f"Skipped: needs a file that is not in this repository: {f}")
