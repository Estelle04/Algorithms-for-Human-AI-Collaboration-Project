"""
strategy3.py
────────────
Strategy 4 (displayed) — Online Adaptive Collaboration (Contextual LinUCB)

Builds on S2 (MC estimation triage) by replacing its static routing policy
with a contextual bandit that adapts online through interaction.

Feature vector φ(x) ∈ ℝ⁷ — derived from S1.5's MC estimation
──────────────────────────────────────────────────────────────
[s_cal, u_epi, u_ale, u_total, u_epi*u_ale, s_cal², 1]

All features come from S1.5's predict_mc() — calibrated MC mean
distribution p̄ and mutual information decomposition. This keeps
S4 fully grounded in S1.5's uncertainty estimates, consistent with
the warm start which uses S1.5's routing decisions.

Shadow pricing
───────────────
Cardiologist capacity is modelled as a finite daily resource. When the
capacity threshold is exhausted, effective escalation cost rises by λ,
incentivising the bandit to concentrate human review on highest-value
patients.

Safe exploration
────────────────
Blocks ahuman if its lower confidence bound falls below the best
non-human arm by margin δ, preventing wasteful escalation before
the bandit has established that human review adds value.
"""

import numpy as np
from config import (
    N_BANDIT_ROUNDS, C_ERR, C_ESC, C_DELAY,
    PROF_ACC_BASE, PROF_ACC_EPI, PROF_ACC_ALE,
    TAU_EPI, TAU_ALE,
    PROF_CAPACITY, LAMBDA_INIT, LAMBDA_STEP, LAMBDA_MAX,
    AMODEL, AHUMAN, AREFUSE, RANDOM_SEED, HUMAN_BUDGET,
    MC_SAMPLES,
)

ACTION_NAMES = {AMODEL: "amodel", AHUMAN: "ahuman", AREFUSE: "arefuse"}

PHI_DIM     = 7       # [s_cal, u_epi, u_ale, u_total, u_epi*u_ale, s_cal², 1]
SAFE_DELTA  = 0.02
GAMMA       = 1.0
COMP_WINDOW = 50


def phi(s_cal, u_epi, u_ale):
    """
    Feature vector from S1 MC estimation.
    Replaces defer_prob (S3-specific) with u_epi*u_ale interaction term.
    """
    u_total = u_epi + u_ale
    return np.array([
        s_cal,
        u_epi,
        u_ale,
        u_total,
        u_epi * u_ale,   # interaction: high when both uncertainties are high
        s_cal ** 2,
        1.0
    ], dtype=np.float64)


# ── Cardiologist simulation ────────────────────────────────────────────────────

def simulate_cardiologist(y_true, u_epi, u_ale, rng):
    """
    Heterogeneous accuracy based on S1's uncertainty decomposition.
    High u_epi → expert resolves ambiguity well.
    High u_ale → even expert struggles.
    """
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

    def ucb(self, phi_x):
        A_inv = np.linalg.inv(self.A)
        mu    = A_inv @ self.b
        bonus = self.alpha * np.sqrt(phi_x @ A_inv @ phi_x)
        return float(mu @ phi_x + bonus)

    def lcb(self, phi_x):
        A_inv = np.linalg.inv(self.A)
        mu    = A_inv @ self.b
        bonus = self.alpha * np.sqrt(phi_x @ A_inv @ phi_x)
        return float(mu @ phi_x - bonus)

    def update(self, phi_x, reward):
        self.A = self.gamma * self.A + np.outer(phi_x, phi_x)
        self.b = self.gamma * self.b + phi_x * reward


# ── Strategy 4 ────────────────────────────────────────────────────────────────

class Strategy3:

    def __init__(self, s1, s15):
        """
        Parameters
        ----------
        s1  : Strategy1 instance — provides predict_mc() for features
        s15 : Strategy15 instance — provides tau_epi, tau_ale, _route()
        """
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

    # ── Feature extraction from S1 ────────────────────────────────────────

    def _get_features(self, X, n_samples=20):
        """
        Compute φ(x) from S1's MC estimation.
        Returns arrays for s_cal, u_epi, u_ale, preds per patient.
        """
        mc_out = self.s1.predict_mc(X, n_samples=n_samples)
        s_cal  = mc_out["p_bar"].max(axis=1)
        u_epi  = mc_out["u_epi"]
        u_ale  = mc_out["u_ale"]
        preds  = mc_out["preds"]
        return s_cal, u_epi, u_ale, preds

    # ── Warm start from S1 routing decisions ──────────────────────────────

    def warm_start(self, X_val, y_val, s1_actions):
        """
        Initialise LinUCB arms from S1's val-set routing decisions.
        Features φ(x) computed from S1's MC estimation.
        Weight 0.3 so live experience dominates.
        """
        print("[S4] Warm starting from S1 offline val data...")
        s_cal_v, u_epi_v, u_ale_v, preds_v = self._get_features(X_val)

        n_updated = {AMODEL: 0, AHUMAN: 0, AREFUSE: 0}

        for idx in range(len(X_val)):
            y_true   = int(y_val[idx])
            u_epi    = float(u_epi_v[idx])
            u_ale    = float(u_ale_v[idx])
            pred     = int(preds_v[idx])
            s_cal    = float(s_cal_v[idx])
            phi_x    = phi(s_cal, u_epi, u_ale)
            action   = int(s1_actions[idx])

            fc_correct = self.rng.random() < PROF_ACC_BASE
            fc_verdict = y_true if fc_correct else (y_true + 1) % 2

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

    # ── Reward ────────────────────────────────────────────────────────────

    def _compute_reward(self, action, y_true, pred, fc_verdict,
                        shadow_lambda):
        c_esc_adj = C_ESC + shadow_lambda
        if action == AMODEL:
            r = (1.0 - C_ERR) if pred == y_true else -C_ERR
        elif action == AHUMAN:
            r = (1.0 if fc_verdict == y_true else 0.0) - c_esc_adj
        else:
            r = -C_DELAY
        r_model  = (1.0 - C_ERR) if pred == y_true else -C_ERR
        r_human  = (1.0 if fc_verdict == y_true else 0.0) - c_esc_adj
        r_refuse = -C_DELAY
        return r, max(r_model, r_human, r_refuse)

    # ── Run ───────────────────────────────────────────────────────────────

    def run(self, X_test, y_test, n_rounds=N_BANDIT_ROUNDS):
        """
        Run contextual LinUCB bandit with S1 MC features.
        Uses replacement sampling for n_rounds > len(X_test).
        """
        total_human_budget = int(n_rounds * HUMAN_BUDGET)
        total_human_used   = 0

        print(f"[S4] Human budget : {total_human_budget} reviews "
              f"({HUMAN_BUDGET:.0%} of {n_rounds} rounds)")
        print(f"[S4] tau_epi      = {self.tau_epi:.4f}")
        print(f"[S4] tau_ale      = {self.tau_ale:.4f}")
        print(f"[S4] gamma        = {GAMMA}  (ridge regression)")
        print(f"[S4] safe_delta   = {SAFE_DELTA}")

        # Replacement sampling — allows n_rounds > len(X_test)
        indices = self.rng.choice(len(X_test), size=n_rounds, replace=True)

        # Pre-compute S1 features for all test patients
        print("[S4] Computing S1 MC uncertainty features...")
        s_cal_all, u_epi_all, u_ale_all, preds_all = \
            self._get_features(X_test, n_samples=MC_SAMPLES)

        # Expertise profile
        epi_mask  = u_epi_all > TAU_EPI
        ale_mask  = (u_ale_all > TAU_ALE) & ~epi_mask
        base_mask = ~epi_mask & ~ale_mask

        # Distribution across rounds (with replacement)
        round_epi  = sum(1 for idx in indices if u_epi_all[idx] > TAU_EPI)
        round_ale  = sum(1 for idx in indices 
                        if u_ale_all[idx] > TAU_ALE and not u_epi_all[idx] > TAU_EPI)
        round_base = len(indices) - round_epi - round_ale

        print(f"[S4] Expertise profile across {len(indices)} rounds "
            f"(with replacement):")
        print(f"  epistemic  (acc={PROF_ACC_EPI:.2f}) : "
            f"{round_epi} ({round_epi/len(indices):.1%})")
        print(f"  baseline   (acc={PROF_ACC_BASE:.2f}) : "
            f"{round_base} ({round_base/len(indices):.1%})")
        print(f"  aleatoric  (acc={PROF_ACC_ALE:.2f}) : "
            f"{round_ale} ({round_ale/len(indices):.1%})")

        blocked = epi_mask.sum()
        print(f"[S4] u_epi override blocks amodel on "
              f"{blocked}/{len(X_test)} ({epi_mask.mean():.1%}) patients")

        cumulative_regret   = 0.0
        n_human_today       = 0
        shadow_lambda       = LAMBDA_INIT
        actions_log         = []
        current_lambda_step = LAMBDA_STEP

        print(f"[S4] Running Contextual LinUCB for {n_rounds} rounds...")

        for t, idx in enumerate(indices):
            y_true   = int(y_test[idx])
            u_epi    = float(u_epi_all[idx])
            u_ale    = float(u_ale_all[idx])
            pred     = int(preds_all[idx])
            s_cal    = float(s_cal_all[idx])
            phi_x    = phi(s_cal, u_epi, u_ale)

            # ── Daily capacity reset + dynamic shadow pricing ──────────
            if t > 0 and t % PROF_CAPACITY == 0:
                n_human_today = 0
                if len(actions_log) >= COMP_WINDOW:
                    w       = slice(-COMP_WINDOW, None)
                    w_act   = np.array(actions_log[w])
                    w_mc    = np.array(self.history["model_correct"][w])
                    w_hc    = np.array(self.history["human_correct"][w])
                    auto_m  = w_act == AMODEL
                    human_m = w_act == AHUMAN
                    if auto_m.sum() > 0 and human_m.sum() > 0:
                        r_m    = (1 - w_mc[auto_m].mean()) * C_ERR
                        r_h    = (1 - w_hc[human_m].mean()) * C_ERR
                        r_team = r_m*auto_m.mean() + r_h*human_m.mean()
                        r_alone = min((1-w_mc.mean())*C_ERR,
                                      (1-PROF_ACC_BASE)*C_ERR)
                        current_lambda_step = (LAMBDA_STEP * 2.0
                                               if r_alone - r_team < 0
                                               else LAMBDA_STEP)

            # ── UCB scores ─────────────────────────────────────────────
            r_samples = {a: arm.ucb(phi_x)
                         for a, arm in self.arms.items()}

            # ── Hard override — high epistemic uncertainty ─────────────
            if u_epi > self.tau_epi:
                r_samples[AMODEL]  = -np.inf
                r_samples[AREFUSE] = -np.inf

            # ── Budget constraints ─────────────────────────────────────
            if n_human_today >= PROF_CAPACITY:
                r_samples[AHUMAN] = -np.inf
            if total_human_used >= total_human_budget:
                r_samples[AHUMAN] = -np.inf

            # ── Safe exploration ───────────────────────────────────────
            if r_samples[AHUMAN] != -np.inf:
                lcb_human      = self.arms[AHUMAN].lcb(phi_x)
                best_non_human = max(r_samples[AMODEL],
                                     r_samples[AREFUSE])
                if lcb_human < best_non_human - SAFE_DELTA:
                    r_samples[AHUMAN] = -np.inf

            # ── Select action ──────────────────────────────────────────
            action = max(r_samples, key=lambda a: r_samples[a])

            # ── Simulate cardiologist ──────────────────────────────────
            fc_verdict = simulate_cardiologist(y_true, u_epi, u_ale,
                                               self.rng)

            if action == AHUMAN:
                n_human_today    += 1
                total_human_used += 1
                if n_human_today >= PROF_CAPACITY:
                    shadow_lambda = min(
                        shadow_lambda + current_lambda_step, LAMBDA_MAX)

            # ── Reward and update ──────────────────────────────────────
            reward, best_reward = self._compute_reward(
                action, y_true, pred, fc_verdict, shadow_lambda)
            cumulative_regret += best_reward - reward
            self.arms[action].update(phi_x, reward)

            # ── Log ────────────────────────────────────────────────────
            actions_log.append(action)
            self.history["round"].append(t)
            self.history["action"].append(action)
            self.history["reward"].append(reward)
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
        print(f"  Final cumulative regret : {cumulative_regret:.4f}")
        print(f"  Final shadow price λ    : {shadow_lambda:.4f}")
        print(f"  Final lambda step       : {current_lambda_step:.4f}")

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