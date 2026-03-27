"""
strategy1.py
────────────
Strategy 1 — MLP full-automation baseline (no routing).

Trains a standard MLP binary classifier on the heart disease dataset
via cross-entropy loss (MLE). No human involvement. Establishes the
cost ceiling that collaboration must improve upon.

Post-training temperature scaling is applied on the val set (NLL
objective) so that S1's calibrated logits are available for S2's
MC estimation uncertainty decomposition.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.special import softmax, log_softmax
from scipy.optimize import minimize_scalar

from config import (
    EPOCHS, LR, WEIGHT_DECAY, BATCH_SIZE, RANDOM_SEED,
    S1_MODEL_PATH, AMODEL, MC_SAMPLES
)
from model import MLPClassifier


class Strategy1:

    def __init__(self):
        torch.manual_seed(RANDOM_SEED)
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model   = MLPClassifier().to(self.device)
        self.T       = 1.0
        self.trained = False
        print(f"[S1] MLP classifier initialised on {self.device}")

    # ── 1. Training ───────────────────────────────────────────────────────

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train MLP via standard cross-entropy (MLE objective)."""
        print(f"\n[S1] Training MLP ({EPOCHS} epochs)...")

        X_t    = torch.tensor(X_train, dtype=torch.float32)
        y_t    = torch.tensor(y_train, dtype=torch.long)
        ds     = TensorDataset(X_t, y_t)
        g      = torch.Generator().manual_seed(RANDOM_SEED)
        loader = DataLoader(ds, batch_size=BATCH_SIZE,
                            shuffle=True, generator=g)

        criterion = nn.CrossEntropyLoss()
        optimiser = torch.optim.Adam(
            self.model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=EPOCHS)

        best_val_acc, best_state = 0.0, None

        for epoch in range(EPOCHS):
            self.model.train()
            total_loss = 0.0
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                loss   = criterion(self.model(xb), yb)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
                total_loss += loss.item()
            scheduler.step()

            if X_val is not None and (epoch + 1) % 10 == 0:
                val_acc = np.mean(self.predict(X_val)["preds"] == y_val)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_state   = {k: v.cpu().clone()
                                    for k, v in self.model.state_dict().items()}
                if (epoch + 1) % 20 == 0:
                    print(f"  Epoch {epoch+1:3d}/{EPOCHS}  "
                          f"loss={total_loss/len(loader):.4f}  "
                          f"val_acc={val_acc:.4f}")

        if best_state:
            self.model.load_state_dict(best_state)
            print(f"  Best val_acc: {best_val_acc:.4f}")
        torch.save(self.model.state_dict(), S1_MODEL_PATH)
        print(f"  Saved to {S1_MODEL_PATH}")
        self.trained = True

    def load(self):
        self.model.load_state_dict(
            torch.load(S1_MODEL_PATH, map_location=self.device))
        self.trained = True
        print(f"[S1] Loaded from {S1_MODEL_PATH}")

    # ── 2. Temperature scaling ────────────────────────────────────────────

    def calibrate(self, X_val, y_val):
        """
        Fit temperature T on val set by minimising NLL (Lecture 1, Sec 1.5.2).
        T is applied in all subsequent predict() and predict_mc() calls.
        """
        raw    = self._forward(X_val)
        logits = raw["logits"]

        def nll(T):
            lp = log_softmax(logits / T, axis=1)
            return -lp[np.arange(len(y_val)), y_val].mean()

        res    = minimize_scalar(nll, bounds=(0.05, 5.0), method="bounded")
        self.T = res.x

        ece_b     = self._ece(softmax(logits,          axis=1), y_val)
        ece_a     = self._ece(softmax(logits / self.T, axis=1), y_val)
        direction = "overconfident" if self.T > 1 else "underconfident"
        print(f"[S1] Temperature scaling: T={self.T:.4f}  "
              f"ECE {ece_b:.4f} → {ece_a:.4f}  ({direction})")
        return self.T

    # ── 3. Inference ──────────────────────────────────────────────────────

    def _forward(self, X):
        """Raw deterministic pass — dropout off, T not applied."""
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model(X_t).cpu().numpy()
        return {"logits": logits, "probs": softmax(logits, axis=1)}

    def predict(self, X):
        """Deterministic inference with T applied."""
        raw   = self._forward(X)
        probs = softmax(raw["logits"] / self.T, axis=1)
        return {
            "logits":    raw["logits"],
            "probs_raw": raw["probs"],
            "probs":     probs,
            "preds":     probs.argmax(axis=1),
            "conf":      probs.max(axis=1),
        }

    def predict_mc(self, X, n_samples=MC_SAMPLES):
        """
        True MC dropout inference — model.train() keeps dropout active.
        Temperature T applied inside each stochastic pass.

        Mutual information decomposition (Lecture 1, Section 1.4):
            p̄(y|x)  = (1/M) Σ_m softmax(f(x; θ_m) / T)
            u_total = H(p̄)
            u_ale   = (1/M) Σ_m H(p_m)
            u_epi   = u_total - u_ale
        """
        self.model.train()
        X_t     = torch.tensor(X, dtype=torch.float32).to(self.device)
        eps     = 1e-7
        samples = []

        with torch.no_grad():
            for _ in range(n_samples):
                logits = self.model(X_t).cpu().numpy()
                probs  = softmax(logits / self.T, axis=1)
                samples.append(probs)

        self.model.eval()

        samples = np.array(samples)
        p_bar   = samples.mean(axis=0)
        p_bar   = np.clip(p_bar, eps, 1.0)
        p_bar  /= p_bar.sum(axis=1, keepdims=True)

        u_total = -(p_bar * np.log(p_bar)).sum(axis=1)
        u_ale   = -(samples * np.log(
            np.clip(samples, eps, 1.0)
        )).sum(axis=2).mean(axis=0)
        u_epi   = np.maximum(u_total - u_ale, 0.0)

        return {
            "p_bar":   p_bar,
            "conf":    p_bar.max(axis=1),
            "preds":   p_bar.argmax(axis=1),
            "u_epi":   u_epi,
            "u_ale":   u_ale,
            "u_total": u_total,
        }

    # ── 4. ECE helper ─────────────────────────────────────────────────────

    def _ece(self, probs, labels, n_bins=10):
        conf  = probs.max(axis=1)
        preds = probs.argmax(axis=1)
        acc   = (preds == labels).astype(float)
        ece   = 0.0
        for lo, hi in zip(np.linspace(0, 1, n_bins+1)[:-1],
                          np.linspace(0, 1, n_bins+1)[1:]):
            mask = (conf > lo) & (conf <= hi)
            if mask.sum() == 0:
                continue
            ece += mask.mean() * abs(acc[mask].mean() - conf[mask].mean())
        return ece

    # ── 5. Evaluate (S1 baseline — no routing) ────────────────────────────

    def evaluate(self, X_test, y_test):
        """
        S1 full-automation baseline.
        All patients routed to amodel. Uses deterministic predict().
        """
        print("\n[S1] Running inference on test set...")
        out    = self.predict(X_test)
        raw    = self._forward(X_test)
        preds  = out["preds"]
        errors = preds != y_test
        n      = len(y_test)

        print(f"  Test accuracy      : {np.mean(preds==y_test):.4f}")
        print(f"  False positives    : {np.sum((preds==1)&(y_test==0))}")
        print(f"  False negatives    : {np.sum((preds==0)&(y_test==1))}")
        print(f"  Mean conf (raw)    : "
              f"{raw['probs'].max(axis=1).mean():.4f}")
        print(f"  Mean conf (T={self.T:.3f}): {out['conf'].mean():.4f}")

        return {
            "accuracy":    np.mean(preds == y_test),
            "logits":      raw["logits"],
            "probs_raw":   raw["probs"],
            "probs_full":  out["probs"],
            "probs":       out["conf"],
            "preds":       preds,
            "y_test":      y_test,
            "errors":      errors,
            "actions":     np.full(n, AMODEL, dtype=int),
            "coverage":    np.ones(n, dtype=bool),
            "esc_rate":    0.0,
            "refuse_rate": 0.0,
            "sel_risk":    errors.mean(),
        }