"""Gate (README round 4): their fine-tuned PanDerm on their split, weighted AUROC within 0.01 of 0.9765. Exit 0 = pass."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, balanced_accuracy_score
d = pd.read_csv(sys.argv[1]); P = d.filter(like="probability_class_").to_numpy(); y = d.true_label.to_numpy(); Y = np.eye(9)[y]
au = roc_auc_score(Y, P, average="weighted")
print(f"FT gate: weighted AUROC {au:.4f} (paper 0.9765 +- 0.01) W-F1 {f1_score(y, P.argmax(1), average='weighted'):.4f} "
      f"BACC {balanced_accuracy_score(y, P.argmax(1)):.4f} acc {(P.argmax(1) == y).mean():.4f}")
sys.exit(0 if abs(au - 0.9765) <= 0.01 else 1)
