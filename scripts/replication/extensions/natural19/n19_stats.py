"""A77 step 4, statistics (python n19_stats.py stats | verify).
Added after scoring, before any statistic was seen: the frozen n19_run.py computes the statistics but json refuses NumPy integers in its counts, so nothing was written.
This script calls the frozen functions unchanged and only turns NumPy scalars into Python numbers of the same value. The frozen files are not edited."""
import sys
import numpy as np
import n19_run as R


def plain(x):
    if isinstance(x, dict): return {plain(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    return x.item() if isinstance(x, np.generic) else x


if __name__ == "__main__":
    frozen = R.compute; R.compute = lambda: plain(frozen()); {"stats": R.stats, "verify": R.verify}[sys.argv[1]]()
