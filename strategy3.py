"""
strategy3.py
────────────
Strategy 4 (displayed) — Online Adaptive Collaboration (Contextual LinUCB)

Feature vector φ(x) ∈ ℝ⁷ — derived from S1.5's MC estimation
──────────────────────────────────────────────────────────────
[s_cal, u_epi, u_ale, u_total, u_epi*u_ale, s_cal², 1]

Shadow pricing (Lagrangian dual ascent)
────────────────────────────────────────
    λ_{t+1} = clip(λ_t + η * (n_human_this_period - PROF_CAPACITY), 0, λ_max)

λ is injected into the ahuman UCB score and into the safe-set comparison
for ahuman, so both action selection and safety filtering use the same
cost-adjusted view of escalation.

Period length (PERIOD_LEN) and per-period capacity (PROF_CAPACITY) are
separate concepts: PERIOD_LEN is the number of rounds per shift/day;
PROF_CAPACITY is the maximum human reviews allowed within that shift.

Safe exploration (Lecture 3 §3.4.1)
─────────────────────────────────────
    A_safe(x_t) = { a : LCB_risk_a(adj) <= mean_risk_a*(adj) + δ }

LHS is the optimistic (lower confidence bound) risk for arm a.
RHS is the mean risk of the current best arm a* — no bonus.
For ahuman, λ is added to both sides so the comparison is consistent
with the λ-adjusted action selection scores.
"""

import numpy as np
from config import (
    N_BANDIT_ROUNDS, C_ERR, C_ESC, C_DELAY,
    PROF_ACC_BASE, PROF_ACC_EPI, PROF_ACC_ALE,
    TAU_EPI, TAU_ALE,
    PROF_CAPACITY, LAMBDA_INIT, LAMBDA_STEP, LAMBDA_MAX,
    AMODEL, AHUMAN, AREFUSE, RANDOM_SEED,
    MC_SAMPLES,
)

ACTION_NAMES = {AMODEL: "amodel", AHUMAN: "ahuman", AREFUSE: "arefuse"}

PHI_DIM    = 7
SAFE_DELTA = 0.05
GAMMA      = 1.0
PERIOD_LEN = 30    # rounds per shift — independent of PROF_CAPACITY


def phi(s_cal, u_epi, u_ale):
    u_total = u_epi + u_ale
    return np.array([
        s_cal,
        u_epi,
        u_ale,
        u_total,
        u_epi * u_ale,
        s_cal ** 2,
        1.0
    ], dtype=np.float64)


# ── Cardiologist simulation ────────────────────────────────────────────────────

def simulate_cardiologist(y_true, u_epi, u_ale, rng):
    if u_epi > TAU_EPI:
        acc = PROF_ACC_EPI
    elif u_ale > TAU_ALE:
        acc = PROF_ACC_ALE
    else:
        acc = PROF_ACC_BASE
    return y_true if rng.random() < acc else (y_true + 1) % 2


# ── LinUCB Arm ────────────────────────────────────────────────────────────────

class LinUCBArm:
    def __init__(self, dim=PHI_DIM, alpha=0.5, gamma=GAMMA):
        self.dim   = dim
        self.alpha = alpha
        self.gamma = gamma
        self.A     = np.eye(dim)
        self.b     = np.zeros(dim)

    @property
    def mu(self):
        return np.linalg.solve(self.A, self.b)

    def _A_inv(self):
        try:  # numerical safety only — A = I + sum of outer products is PD in theory
            return np.linalg.inv(self.A)
        except np.linalg.LinAlgError:
            return np.linalg.inv(self.A + 1e-6 * np.eye(self.dim))

    def ucb(self, phi_x):
        A_inv = self._A_inv()
        mu    = A_inv @ self.b
        inner = float(phi_x @ A_inv @ phi_x)
        bonus = self.alpha * np.sqrt(max(inner, 0.0))
        return float(mu @ phi_x + bonus)

    def risk_ucb(self, phi_x):
        """UCB on risk = -mu^T phi + bonus. Used for action selection."""
        A_inv = self._A_inv()
        mu    = A_inv @ self.b
        inner = float(phi_x @ A_inv @ phi_x)
        bonus = self.alpha * np.sqrt(max(inner, 0.0))
        return float(-mu @ phi_x + bonus)

    def risk_mean(self, phi_x):
        """Mean risk estimate = -mu^T phi. Used as RHS of safe set."""
        A_inv = self._A_inv()
        mu    = A_inv @ self.b
        return float(-mu @ phi_x)

    def risk_lcb(self, phi_x):
        """LCB on risk = -mu^T phi - bonus. Used as LHS of safe set.
        Optimistic risk estimate — assumes risk is at its lowest plausible value."""
        A_inv = self._A_inv()
        mu    = A_inv @ self.b
        inner = float(phi_x @ A_inv @ phi_x)
        bonus = self.alpha * np.sqrt(max(inner, 0.0))
        return float(-mu @ phi_x - bonus)

    def update(self, phi_x, reward):
        self.A = self.gamma * self.A + np.outer(phi_x, phi_x)
        self.b = self.gamma * self.b + phi_x * reward


# ── Strategy 4 ────────────────────────────────────────────────────────────────

class Strategy3:

    def __init__(self, s1, s15):
        self.s1      = s1
        self.s15     = s15
        self.tau_epi = s15.tau_epi
        self.tau_ale = s15.tau_ale
        self.rng     = np.random.default_rng(RANDOM_SEED)
        self.arms    = {a: LinUCBArm() for a in [AMODEL, AHUMAN, AREFUSE]}
        self.history = {
            "round":             [],
            "action":            [],
            "reward":            [],
            "cumulative_regret": [],
            "escalation_rate":   [],
            "shadow_lambda":     [],
            "model_correct":     [],
            "human_correct":     [],
        }

    def _get_features(self, X, n_samples=20):
        mc_out = self.s1.predict_mc(X, n_samples=n_samples)
        s_cal  = mc_out["p_bar"].max(axis=1)
        u_epi  = mc_out["u_epi"]
        u_ale  = mc_out["u_ale"]
        preds  = mc_out["preds"]
        return s_cal, u_epi, u_ale, preds

    def warm_start(self, X_val, y_val, s15_actions):
        print("[S4] Warm starting from S1.5 (MC triage) val-set routing decisions...")
        s_cal_v, u_epi_v, u_ale_v, preds_v = self._get_features(X_val)
        n_updated = {AMODEL: 0, AHUMAN: 0, AREFUSE: 0}

        for idx in range(len(X_val)):
            y_true = int(y_val[idx])
            u_epi  = float(u_epi_v[idx])
            u_ale  = float(u_ale_v[idx])
            pred   = int(preds_v[idx])
            s_cal  = float(s_cal_v[idx])
            phi_x  = phi(s_cal, u_epi, u_ale)
            action = int(s15_actions[idx])

            # Use simulate_cardiologist so warm-start human arm reward
            # uses the same uncertainty-dependent accuracy profile as
            # the online rounds — not the flat PROF_ACC_BASE draw.
            fc_verdict = simulate_cardiologist(y_true, u_epi, u_ale,
                                               self.rng)

            if action == AMODEL:
                r = (1.0 - C_ERR) if pred == y_true else -C_ERR
            elif action == AHUMAN:
                r = (1.0 if fc_verdict == y_true else 0.0) - C_ESC
            else:
                r = -C_DELAY

            self.arms[action].A += np.outer(phi_x, phi_x) * 0.3
            self.arms[action].b += phi_x * r * 0.3
            n_updated[action]   += 1

        print("  Warm start complete:")
        for a, arm in self.arms.items():
            print(f"    {ACTION_NAMES[a]:<10} "
                  f"updated={n_updated[a]:>4}  "
                  f"mu_mean={arm.mu.mean():+.4f}")

    def _compute_reward(self, action, y_true, pred, fc_verdict,
                        shadow_lambda, u_epi, u_ale, s_cal):
        # ── Chosen reward (expected, for consistency with pseudo-regret) ─
        # Both chosen and oracle use expected rewards so regret measures
        # the gap between arm expectations — not noise from realised draws.
        # Note: the arm *update* still uses the realised reward (below)
        # so the bandit learns from actual outcomes; only regret uses expectations.
        c_esc_adj = C_ESC + shadow_lambda
        if action == AMODEL:
            chosen = s_cal - C_ERR               # E[reward | amodel]
        elif action == AHUMAN:
            if u_epi > TAU_EPI:
                chosen_acc = PROF_ACC_EPI
            elif u_ale > TAU_ALE:
                chosen_acc = PROF_ACC_ALE
            else:
                chosen_acc = PROF_ACC_BASE
            chosen = chosen_acc - c_esc_adj      # E[reward | ahuman] with λ
        else:
            chosen = -C_DELAY

        # ── Pseudo-regret oracle ───────────────────────────────────────
        # Uses *expected* arm rewards for all arms — no realised outcomes.
        # This matches the definition of pseudo-regret (Bubeck & Cesa-
        # Bianchi 2012): regret w.r.t. the best arm in expectation, not
        # the best realised outcome.
        #
        # amodel : E[reward] = s_cal * (1 - C_ERR) + (1 - s_cal) * (-C_ERR)
        #                    = s_cal - C_ERR
        #          s_cal is the MC dropout calibrated confidence — the
        #          model's own estimate of p(ŷ = y | x), so this is a
        #          proper expected reward without using the realised label.
        # ahuman : E[reward] = prof_acc - C_ESC, using the known
        #          cardiologist accuracy profile for this uncertainty type.
        # arefuse: deterministic — no expectation needed.
        if u_epi > TAU_EPI:
            prof_acc = PROF_ACC_EPI
        elif u_ale > TAU_ALE:
            prof_acc = PROF_ACC_ALE
        else:
            prof_acc = PROF_ACC_BASE

        r_model  = s_cal - C_ERR             # E[reward | amodel]
        r_human  = prof_acc - C_ESC - shadow_lambda  # E[reward | ahuman] — no λ
        r_refuse = -C_DELAY                  # deterministic
        best = max(r_model, r_human, r_refuse)
        return chosen, best

    def run(self, X_test, y_test, n_rounds=N_BANDIT_ROUNDS):
        total_human_used   = 0  # tracked for reporting only
        print(f"[S4] Period length : {PERIOD_LEN} rounds per shift")
        print(f"[S4] Capacity/shift: {PROF_CAPACITY} human reviews")
        print(f"[S4] tau_epi       = {self.tau_epi:.4f}")
        print(f"[S4] tau_ale       = {self.tau_ale:.4f}")
        print(f"[S4] gamma         = {GAMMA}")
        print(f"[S4] safe_delta    = {SAFE_DELTA}")
        print(f"[S4] lambda_step   = {LAMBDA_STEP}  (dual ascent η)")

        indices = self.rng.choice(len(X_test), size=n_rounds, replace=True)

        print("[S4] Computing S1 MC uncertainty features...")
        s_cal_all, u_epi_all, u_ale_all, preds_all = \
            self._get_features(X_test, n_samples=MC_SAMPLES)

        epi_mask = u_epi_all > TAU_EPI
        ale_mask = (u_ale_all > TAU_ALE) & ~epi_mask

        round_epi  = sum(1 for idx in indices if u_epi_all[idx] > TAU_EPI)
        round_ale  = sum(1 for idx in indices
                         if u_ale_all[idx] > TAU_ALE
                         and not u_epi_all[idx] > TAU_EPI)
        round_base = len(indices) - round_epi - round_ale

        print(f"[S4] Expertise profile across {len(indices)} rounds "
              f"(with replacement):")
        print(f"  epistemic  (acc={PROF_ACC_EPI:.2f}) : "
              f"{round_epi} ({round_epi/len(indices):.1%})")
        print(f"  baseline   (acc={PROF_ACC_BASE:.2f}) : "
              f"{round_base} ({round_base/len(indices):.1%})")
        print(f"  aleatoric  (acc={PROF_ACC_ALE:.2f}) : "
              f"{round_ale} ({round_ale/len(indices):.1%})")

        for label, arr_u in [("u_epi", u_epi_all), ("u_ale", u_ale_all)]:
            pcts = np.percentile(arr_u, [50, 75, 90, 95, 99])
            print(f"[S4] {label} percentiles  "
                  f"p50={pcts[0]:.4f}  p75={pcts[1]:.4f}  "
                  f"p90={pcts[2]:.4f}  p95={pcts[3]:.4f}  "
                  f"p99={pcts[4]:.4f}")

        if epi_mask.sum() == 0:
            fallback_tau = float(np.percentile(u_epi_all, 80))
            print(f"[S4] NOTE: TAU_EPI={self.tau_epi:.4f} exceeds all u_epi "
                  f"values. Safe set handles routing. "
                  f"Suggested p80={fallback_tau:.4f} for cardiologist sim.")

        cumulative_regret = 0.0
        n_human_today     = 0
        shadow_lambda     = LAMBDA_INIT
        actions_log       = []

        print(f"[S4] Running Contextual LinUCB for {n_rounds} rounds...")

        for t, idx in enumerate(indices):
            y_true = int(y_test[idx])
            u_epi  = float(u_epi_all[idx])
            u_ale  = float(u_ale_all[idx])
            pred   = int(preds_all[idx])
            s_cal  = float(s_cal_all[idx])
            phi_x  = phi(s_cal, u_epi, u_ale)

            # ── Period boundary: dual ascent update for λ ──────────────
            # PERIOD_LEN defines the shift length independently of
            # PROF_CAPACITY (the per-shift human review budget).
            #
            #   λ_{t+1} = clip(λ_t + η * (n_human_this_period - PROF_CAPACITY), 0, λ_max)
            #
            # Subgradient g = n_human - capacity:
            #   g > 0 → over capacity → raise λ
            #   g < 0 → under capacity → lower λ
            #   g = 0 → exactly at capacity → λ unchanged
            if t > 0 and t % PERIOD_LEN == 0:
                subgradient   = n_human_today - PROF_CAPACITY
                shadow_lambda = float(np.clip(
                    shadow_lambda + LAMBDA_STEP * subgradient,
                    0.0, LAMBDA_MAX
                ))
                n_human_today = 0

            # ── Risk LCB scores (lower = better — optimistic selection) ────
            # r̂_a = -μ_a^T φ - α√(φ^T A_a^{-1} φ)  (optimistic: lowest plausible risk)
            # Action selection minimises risk LCB (= maximise reward UCB); λ added to ahuman's
            # risk so budget pressure makes escalation look more expensive.
            r_samples = {a: arm.risk_lcb(phi_x)
                         for a, arm in self.arms.items()}

            # ── λ-adjusted risk for ahuman ─────────────────────────────
            r_samples[AHUMAN] += shadow_lambda

            # ── Safe set A_safe(x_t) — Lecture 3 §3.4.1 ──────────────
            # Lecture definition (risk space):
            #
            #   LCB_risk(a) <= mean_risk(a*) + δ
            #
            # LHS: optimistic (low) risk estimate for arm a.
            # RHS: mean risk of the current best arm a* (no bonus).
            # An arm is admissible if even its optimistic risk is not
            # substantially worse than the best arm's mean risk.
            #
            # For ahuman, λ is added to both LCB and mean so the
            # safe-set comparison uses the same cost-adjusted view
            # as action selection.
            #
            # Only runs when ≥2 arms are active. Never prunes all arms.
            active = [a for a in [AMODEL, AHUMAN, AREFUSE]
                      if r_samples[a] != np.inf]

            if len(active) >= 2:
                def risk_lcb_adj(a):
                    base = self.arms[a].risk_lcb(phi_x)
                    return base + shadow_lambda if a == AHUMAN else base

                def risk_mean_adj(a):
                    base = self.arms[a].risk_mean(phi_x)
                    return base + shadow_lambda if a == AHUMAN else base

                # a* = arm with lowest adjusted mean risk
                best_mean_risk = min(risk_mean_adj(a) for a in active)
                pruned = [a for a in active
                          if risk_lcb_adj(a) > best_mean_risk + SAFE_DELTA]
                if len(pruned) < len(active):
                    for a in pruned:
                        r_samples[a] = np.inf

            # ── Last-resort fallback ───────────────────────────────────
            if all(v == np.inf for v in r_samples.values()):
                r_samples[AREFUSE] = 0.0  # neutral risk fallback

            # ── Select action ──────────────────────────────────────────
            action = min(r_samples, key=lambda a: r_samples[a])

            # ── Simulate cardiologist ──────────────────────────────────
            fc_verdict = simulate_cardiologist(y_true, u_epi, u_ale, self.rng)

            if action == AHUMAN:
                n_human_today    += 1
                total_human_used += 1

            # ── Reward, regret, update ─────────────────────────────────
            chosen_reward, best_reward = self._compute_reward(
                action, y_true, pred, fc_verdict, shadow_lambda,
                u_epi, u_ale, s_cal)

            regret_t           = best_reward - chosen_reward
            cumulative_regret += regret_t

            # Arm update uses realised reward so the bandit learns
            # from actual outcomes, not just expectations.
            c_esc_adj_realised = C_ESC + shadow_lambda
            if action == AMODEL:
                realised_reward = (1.0 - C_ERR) if pred == y_true else -C_ERR
            elif action == AHUMAN:
                realised_reward = (1.0 if fc_verdict == y_true else 0.0) - c_esc_adj_realised
            else:
                realised_reward = -C_DELAY
            self.arms[action].update(phi_x, realised_reward)

            # ── Log ────────────────────────────────────────────────────
            actions_log.append(action)
            self.history["round"].append(t)
            self.history["action"].append(action)
            self.history["reward"].append(chosen_reward)
            self.history["cumulative_regret"].append(cumulative_regret)
            self.history["escalation_rate"].append(
                np.mean(np.array(actions_log) == AHUMAN))
            self.history["shadow_lambda"].append(shadow_lambda)
            self.history["model_correct"].append(int(pred == y_true))
            self.history["human_correct"].append(int(fc_verdict == y_true))

        arr = np.array(actions_log)
        print(f"\n[S4] Summary ({n_rounds} rounds):")
        for a, name in ACTION_NAMES.items():
            print(f"  {name}: {(arr==a).sum()} ({np.mean(arr==a):.1%})")
        print(f"  Total human used        : {total_human_used} ({total_human_used/n_rounds:.1%} of rounds)")
        print(f"  Final cumulative regret : {cumulative_regret:.4f}")
        print(f"  Final shadow price λ    : {shadow_lambda:.4f}")

        print("\nLearned arm weight vectors μ_a:")
        for a, arm in self.arms.items():
            mu_str = " ".join(f"{v:+.3f}" for v in arm.mu)
            print(f"  {ACTION_NAMES[a]:<10} μ=[{mu_str}]")

        return self.history

    def get_arm_params(self):
        return {
            a: {"mu": arm.mu.tolist(), "mean": float(arm.mu.mean())}
            for a, arm in self.arms.items()
        }