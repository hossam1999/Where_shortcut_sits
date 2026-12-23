"""The added statistics script changes number types only."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts/replication/extensions/natural19"))
import n19_stats as Z


def test_plain_keeps_values_and_types_json_accepts():
    x = {"a": np.int64(7), "b": [np.float64(.1), 2, None, "t", True], "c": {"d": np.bool_(True), "e": float("nan")}}; y = Z.plain(x)
    assert type(y["a"]) is int and y["a"] == 7 and y["b"] == [.1, 2, None, "t", True] and y["c"]["d"] is True and np.isnan(y["c"]["e"]); json.dumps(y)
