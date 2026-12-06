"""GPU multinomial logistic regression with sklearn's exact objective (class_weight='balanced'):
  min_W,b  C * sum_i w_{y_i} * CE(x_i W + b, y_i) + 0.5 * ||W||^2   (intercept not penalised),  w_c = n / (K * n_c).
Convex -> same optimum as sklearn's lbfgs; solved with torch L-BFGS (strong Wolfe) on GPU to gradient tol 1e-6."""
import numpy as np, torch


class FastLR:
    def __init__(self, C=1.0, max_iter=500, wpow=1.0):
        self.C, self.max_iter, self.wpow = C, max_iter, wpow   # wpow: 1 = balanced (sklearn), 0.5 = sqrt, 0 = unweighted

    def fit(self, X, y):
        X = torch.as_tensor(X, dtype=torch.float64, device="cuda"); y = torch.as_tensor(y, dtype=torch.long, device="cuda")
        K = int(y.max()) + 1; n = len(y); cnt = torch.bincount(y, minlength=K).double()
        w = ((n / (K * cnt.clamp(min=1))) ** self.wpow)[y]
        W = torch.zeros(X.shape[1], K, dtype=torch.float64, device="cuda", requires_grad=True)
        b = torch.zeros(K, dtype=torch.float64, device="cuda", requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=self.max_iter, tolerance_grad=1e-6, tolerance_change=1e-12,
                                history_size=50, line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            loss = self.C * (w * torch.nn.functional.cross_entropy(X @ W + b, y, reduction="none")).sum() + 0.5 * (W * W).sum()
            loss.backward(); return loss
        opt.step(closure)
        self.W, self.b = W.detach(), b.detach(); return self

    def predict_proba(self, X):
        X = torch.as_tensor(X, dtype=torch.float64, device="cuda")
        return torch.softmax(X @ self.W + self.b, 1).cpu().numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
