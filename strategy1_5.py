"""
strategy1_5.py
──────────────
Strategy 2 (displayed) — MC Estimation Uncertainty Triage

Builds on S1 (which handles training and temperature scaling) with:
  1. True MC dropout uncertainty decomposition
  2. Three-way routing:
         u_epi > τ_epi                    → ahuman
         u_epi ≤ τ_epi, u_ale > τ_ale    → arefuse
         otherwise                         → amodel

Temperature scaling is inherited from S1.calibrate() — T is applied
inside each MC forward pass in s1.predict_mc().

The routing is post-hoc and does not require retraining the model.

Cost model (consistent between tune_thresholds and evaluate)
─────────────────────────────────────────────────────────────
R(π) = err_rate_auto * auto_rate * C_ERR          ← automated error risk
     + (1 - PROF_ACC_BASE) * esc_rate * C_ERR     ← human error risk
     + esc_rate * C_ESC                            ← escalation cost
     + ref_rate * C_DELAY                          ← deferral cost

Both tune_thresholds and evaluate use this same expression so the
validation objective and test-time total cost measure the same thing.
"""

import numpy as np
from config import (
    C_ESC, C_ERR, C_DELAY,
    AMODEL, AHUMAN, AREFUSE,
    PROF_ACC_BASE, MC_SAMPLES,
)

try:
    from config import TAU_EPI_S15, TAU_ALE_S15
except ImportError:
    TAU_EPI_S15 = 0.10
    TAU_ALE_S15 = 0.50


class Strategy15:
    """
    MC estimation uncertainty triage.
    S1 handles training and calibration. S2 only computes uncertainty
    and grid-searches routing thresholds.
    """

    def __init__(self):
        self.tau_star = 1.0 - C_ESC / C_ERR
        self.tau_epi  = TAU_EPI_S15
        self.tau_ale  = TAU_ALE_S15
        print(f"[S1.5] τ* = 1 - {C_ESC}/{C_ERR} = {self.tau_star:.4f}")
        print(f"[S1.5] Initial τ_epi={self.tau_epi:.4f}  "
              f"τ_ale={self.tau_ale:.4f}  (will be tuned on val set)")

    # ── Routing ────────────────────────────────────────────────────────────

    def _route(self, u_epi, u_ale, tau_epi=None, tau_ale=None):
        te = tau_epi if tau_epi is not None else self.tau_epi
        ta = tau_ale if tau_ale is not None else self.tau_ale
        n  = len(u_epi)
        actions = np.full(n, AMODEL, dtype=int)
        actions[u_epi > te] = AHUMAN
        actions[(u_epi <= te) & (u_ale > ta)] = AREFUSE
        return actions

    # ── Shared cost function ───────────────────────────────────────────────

    @staticmethod
    def _compute_risk(errors, actions, automated):
        """
        R(π) consistent with the lecture's action-risk formulation.
        Includes human error risk so escalation is not treated as free.
        """
        esc_rate = np.mean(actions == AHUMAN)
        ref_rate = np.mean(actions == AREFUSE)
        err_rate = errors[automated].mean() if automated.sum() > 0 else 0.0

        cost_err = err_rate * automated.mean() * C_ERR
        cost_hum = (1 - PROF_ACC_BASE) * esc_rate * C_ERR  # human error risk
        cost_esc = esc_rate * C_ESC                          # consultation cost
        cost_dly = ref_rate * C_DELAY
        cost_tot = cost_err + cost_hum + cost_esc + cost_dly
        return cost_err, cost_hum, cost_esc, cost_dly, cost_tot

    # ── Threshold tuning ───────────────────────────────────────────────────

    def tune_thresholds(self, s1, X_val, y_val):
        """
        Compute MC estimation uncertainty on val set.
        Grid-search (τ_epi, τ_ale) to minimise R(π).
        T is already applied inside s1.predict_mc().
        """
        print(f"\n[S1.5] MC estimation on val set "
              f"(M={MC_SAMPLES}, T={s1.T:.4f})...")

        mc_out = s1.predict_mc(X_val, n_samples=MC_SAMPLES)
        u_epi  = mc_out["u_epi"]
        u_ale  = mc_out["u_ale"]
        preds  = mc_out["preds"]
        errors = preds != y_val

        print(f"  u_epi : [{u_epi.min():.4f}, {u_epi.max():.4f}]  "
              f"mean={u_epi.mean():.4f}")
        print(f"  u_ale : [{u_ale.min():.4f}, {u_ale.max():.4f}]  "
              f"mean={u_ale.mean():.4f}")
        print(f"  u_total mean: {mc_out['u_total'].mean():.4f}")

        epi_grid = np.linspace(np.percentile(u_epi, 5),
                               np.percentile(u_epi, 95), 30)
        ale_grid = np.linspace(np.percentile(u_ale, 5),
                               np.percentile(u_ale, 95), 30)

        MIN_AUTO  = 0.05
        best_risk = np.inf
        best_te, best_ta = self.tau_epi, self.tau_ale

        for te in epi_grid:
            for ta in ale_grid:
                actions   = self._route(u_epi, u_ale, te, ta)
                automated = actions == AMODEL
                if automated.mean() < MIN_AUTO:
                    continue
                _, _, _, _, r_pi = self._compute_risk(errors, actions,
                                                       automated)
                if r_pi < best_risk:
                    best_risk = r_pi
                    best_te, best_ta = te, ta

        self.tau_epi = best_te
        self.tau_ale = best_ta
        actions_val  = self._route(u_epi, u_ale)

        print(f"  Best: τ_epi={self.tau_epi:.4f}  "
              f"τ_ale={self.tau_ale:.4f}  val R(π)={best_risk:.4f}")
        print(f"  Automated : {(actions_val==AMODEL).mean():.1%}")
        print(f"  Escalated : {(actions_val==AHUMAN).mean():.1%}")
        print(f"  Refused   : {(actions_val==AREFUSE).mean():.1%}")
        return {"tau_epi": self.tau_epi, "tau_ale": self.tau_ale}

    # ── Evaluate ───────────────────────────────────────────────────────────

    def evaluate(self, s1, X_test, y_test):
        """Route test set using MC estimation from S1."""
        print(f"  MC estimation on test set "
              f"(M={MC_SAMPLES}, T={s1.T:.4f})...")

        mc_out = s1.predict_mc(X_test, n_samples=MC_SAMPLES)
        u_epi  = mc_out["u_epi"]
        u_ale  = mc_out["u_ale"]
        preds  = mc_out["preds"]
        p_bar  = mc_out["p_bar"]

        actions  = self._route(u_epi, u_ale)
        errors   = preds != y_test
        auto     = actions == AMODEL
        n        = len(y_test)

        esc_rate = np.mean(actions == AHUMAN)
        ref_rate = np.mean(actions == AREFUSE)
        sel_risk = errors[auto].mean() if auto.sum() > 0 else np.nan
        full_acc = np.mean(preds == y_test)

        cost_err, cost_hum, cost_esc, cost_dly, cost_tot = \
            self._compute_risk(errors, actions, auto)

        print(f"\n[S1.5] Results (N={n}):")
        print(f"  τ_epi={self.tau_epi:.4f}  τ_ale={self.tau_ale:.4f}")
        print(f"  Full accuracy  : {full_acc:.4f}")
        print(f"  Automated      : {auto.sum()} ({auto.mean():.1%})")
        print(f"  Escalated      : "
              f"{(actions==AHUMAN).sum()} ({esc_rate:.1%})")
        print(f"  Refused        : "
              f"{(actions==AREFUSE).sum()} ({ref_rate:.1%})")
        if not np.isnan(sel_risk):
            print(f"  Selective risk : {sel_risk:.4f}")
        print(f"  Cost breakdown :")
        print(f"    Auto error   : {cost_err:.4f}")
        print(f"    Human error  : {cost_hum:.4f}")
        print(f"    Escalation   : {cost_esc:.4f}")
        print(f"    Deferral     : {cost_dly:.4f}")
        print(f"  Total cost     : {cost_tot:.4f}")

        return {
            "accuracy":    full_acc,
            "actions":     actions,
            "preds":       preds,
            "y_test":      y_test,
            "errors":      errors,
            "coverage":    auto,
            "esc_rate":    esc_rate,
            "refuse_rate": ref_rate,
            "sel_risk":    sel_risk,
            "probs":       mc_out["conf"],
            "probs_full":  p_bar,
            "u_epi":       u_epi,
            "u_ale":       u_ale,
            "cost_err":    cost_err,
            "cost_esc":    cost_esc + cost_hum,  # total human-related cost
            "cost_dly":    cost_dly,
            "cost_tot":    cost_tot,
        }