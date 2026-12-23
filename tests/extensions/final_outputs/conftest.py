import sys
from pathlib import Path
R = Path(__file__).resolve().parents[3]; sys.path[:0] = [str(R / "scripts/replication/extensions/final_outputs"), str(R / "src")]
