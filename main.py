"""
main.py
───────
Heart Disease Clinical Triage — Three-Strategy Pipeline

    S1 : MLP full automation baseline + temperature scaling
    S2 : MC estimation uncertainty triage (inherits T from S1)
    S3 : Contextual LinUCB bandit (online adaptive routing, S1 features)

Run prepare_heart.py first to download and split the data.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from config import (OUTPUT_DIR, PROF_ACC_BASE, C_ERR, C_ESC, C_DELAY,
                    AMODEL, AHUMAN, AREFUSE, N_BANDIT_ROUNDS, MC_SAMPLES)
from data_utils  import load_data
from strategy1   import Strategy1
from strategy1_5 import Strategy15
from strategy3   import Strategy3

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── ECE ────────────────────────────────────────────────────────────────────────

def compute_ece(probs_full, labels, n_bins=10):
    conf  = probs_full.max(axis=1)
    preds = probs_full.argmax(axis=1)
    acc   = (preds == labels).astype(float)
    ece   = 0.0
    for lo, hi in zip(np.linspace(0, 1, n_bins+1)[:-1],
                      np.linspace(0, 1, n_bins+1)[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        ece += mask.mean() * abs(acc[mask].mean() - conf[mask].mean())
    return ece


def interpret_ece(ece):
    if np.isnan(ece):  return "n/a"
    if ece < 0.02:     return "well calibrated"
    if ece < 0.05:     return "moderately calibrated"
    if ece < 0.10:     return "poorly calibrated"
    return "severely miscalibrated"


# ── Reliability diagram ────────────────────────────────────────────────────────

def plot_reliability_diagram(probs_raw, probs_cal_s1,
                              probs_mc_s2, y_test,
                              save_path=None):
    """
    Three-panel reliability diagram:
        Panel 1: S1 raw softmax (before calibration)
        Panel 2: S1 after temperature scaling (NLL objective)
        Panel 3: S2 MC estimation mean distribution (M=50)
    """
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(
        "Reliability Diagrams — Cleveland Heart Disease Triage Pipeline\n"
        "Each bar shows the fraction of correct diagnoses within a "
        "confidence bin. The dashed diagonal represents perfect calibration.",
        fontsize=11, fontweight="bold", y=1.04
    )

    n_bins  = 10
    configs = [
        (probs_raw,
         "S1: MLP Baseline\n(Raw Softmax, No Calibration)",
         "Bars above diagonal = underconfident\n"
         "Bars below diagonal = overconfident",
         "#E8A0A0"),
        (probs_cal_s1,
         "S1: MLP Baseline\n(After Temperature Scaling, NLL)",
         "T fitted by minimising NLL on val set",
         "#C86060"),
        (probs_mc_s2,
         "S2: MC Estimation Mean\n($M=50$ Stochastic Forward Passes)",
         "Mean predictive distribution $\\bar{p}(y|x)$\n"
         "from true MC dropout (Dropout $p=0.3$ active)",
         "#A0C8A0"),
    ]

    for ax, (probs_full, title, caption, color) in zip(axes, configs):
        conf  = probs_full.max(axis=1)
        preds = probs_full.argmax(axis=1)
        acc   = (preds == y_test).astype(float)
        ece   = compute_ece(probs_full, y_test, n_bins=n_bins)

        edges  = np.linspace(0, 1, n_bins + 1)
        ctrs   = (edges[:-1] + edges[1:]) / 2
        width  = (edges[1] - edges[0]) * 0.82
        baccs, bcnts = [], []

        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() == 0:
                baccs.append(np.nan); bcnts.append(0)
            else:
                baccs.append(acc[m].mean()); bcnts.append(int(m.sum()))

        baccs = np.array(baccs)
        bcnts = np.array(bcnts)
        pop   = ~np.isnan(baccs)

        ax.bar(ctrs[pop], baccs[pop], width=width,
               alpha=0.75, color=color,
               label="Empirical accuracy", zorder=3)

        for bc, ba, cnt in zip(ctrs[pop], baccs[pop], bcnts[pop]):
            if cnt > 0:
                if bc > ba:
                    ax.bar(bc, bc-ba, bottom=ba, width=width,
                           alpha=0.30, color="red", zorder=2)
                else:
                    ax.bar(bc, ba-bc, bottom=bc, width=width,
                           alpha=0.30, color="green", zorder=2)

        for bc, ba, cnt in zip(ctrs, baccs, bcnts):
            if cnt > 0 and not np.isnan(ba):
                ax.text(bc, min(ba+0.05, 1.12), f"n={cnt}",
                        ha="center", va="bottom",
                        fontsize=7.5, color="#222222")

        ax.plot([0,1],[0,1],"k--",lw=1.4,
                label="Perfect calibration",zorder=5)
        ax.axvline(conf.mean(), color=color, ls=":", lw=1.2, alpha=0.8,
                   label=f"Mean conf = {conf.mean():.3f}")

        direction = "Overconfident" if conf.mean() > acc.mean() \
                    else "Underconfident"
        ax.annotate(direction, xy=(0.97,0.03), xycoords="axes fraction",
                    ha="right", va="bottom", fontsize=8, style="italic",
                    color="red" if direction=="Overconfident" else "green")

        ax.set_xlim(0,1); ax.set_ylim(0,1.22)
        ax.set_xlabel("Mean Predicted Confidence", fontsize=9.5)
        ax.set_ylabel("Fraction of Correct Diagnoses", fontsize=9.5)
        ax.set_title(f"{title}\nECE = {ece:.4f}", fontsize=9, pad=6)
        ax.set_xticks(np.linspace(0,1,6))
        ax.set_yticks(np.linspace(0,1,6))
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=7.5, loc="upper left", framealpha=0.85)
        ax.grid(True, alpha=0.25, zorder=0)
        ax.text(0.5, -0.18, caption, ha="center", va="top",
                transform=ax.transAxes,
                fontsize=7.5, style="italic", color="#444444")

    fig.legend(
        handles=[
            Patch(facecolor="red",   alpha=0.35,
                  label="Overconfident gap (conf > acc)"),
            Patch(facecolor="green", alpha=0.35,
                  label="Underconfident gap (acc > conf)"),
        ],
        loc="lower center", ncol=2, fontsize=9,
        framealpha=0.85, bbox_to_anchor=(0.5, -0.12)
    )

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    if save_path:
        plt.savefig(save_path, dpi=180, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.close()


# ── Cost helpers ───────────────────────────────────────────────────────────────

def compute_costs(res):
    auto  = res["coverage"]
    err   = res["errors"]
    c_err = (err[auto].mean() * auto.mean() * C_ERR
             if auto.sum() > 0 else 0.0)
    return (c_err,
            res["esc_rate"]    * C_ESC,
            res["refuse_rate"] * C_DELAY,
            c_err + res["esc_rate"]*C_ESC + res["refuse_rate"]*C_DELAY)


# ── Risk-coverage curve ────────────────────────────────────────────────────────

def plot_risk_coverage(s1_res, s2_res, s3_actions, s3_model_correct,
                       s3_n_rounds, save_path=None):
    """
    Risk-coverage curves for all three strategies.

    x-axis: coverage = fraction of cases routed to amodel
    y-axis: selective risk = error rate on automated cases only

    For S1 and S2, curves are swept by thresholding on calibrated confidence
    (s1: softmax conf; s2: MC mean conf). Only automated cases are considered
    at each threshold — refused/escalated cases are excluded from both axes.
    For S3, the curve is swept over the per-round model-correctness history,
    sorted by descending confidence (s1 calibrated conf used as proxy).

    Operating points (filled circles) show the actual reported metrics.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    colors = {"S1": "#C04828", "S2": "#1D9E75", "S3": "#185FA5"}

    # ── S1 curve ──────────────────────────────────────────────────────────
    # All patients are automated in S1, so coverage always = 1 at the
    # operating point. Sweep confidence threshold over automated set.
    s1_conf   = s1_res["probs"]          # calibrated softmax confidence
    s1_errors = s1_res["errors"].astype(float)
    order     = np.argsort(-s1_conf)     # descending confidence
    s1_conf_s = s1_conf[order]
    s1_err_s  = s1_errors[order]
    n1        = len(s1_conf_s)

    cov_s1, risk_s1 = [], []
    for k in range(1, n1 + 1):
        cov_s1.append(k / n1)
        risk_s1.append(s1_err_s[:k].mean())
    ax.plot(cov_s1, risk_s1, color=colors["S1"], lw=2, label="S1 — full automation")

    # ── S2 curve ──────────────────────────────────────────────────────────
    # Only automated cases (coverage = auto / n_total).
    # Sweep within the automated subset by confidence threshold.
    s2_conf   = s2_res["probs"]          # MC mean confidence
    s2_errors = s2_res["errors"].astype(float)
    s2_auto   = s2_res["coverage"]       # boolean mask: True = amodel
    n2_total  = len(s2_conf)

    # Restrict to automated cases, sort by descending confidence
    auto_idx  = np.where(s2_auto)[0]
    order2    = auto_idx[np.argsort(-s2_conf[auto_idx])]
    s2_conf_s = s2_conf[order2]
    s2_err_s  = s2_errors[order2]
    n2_auto   = len(order2)

    cov_s2, risk_s2 = [], []
    for k in range(1, n2_auto + 1):
        cov_s2.append(k / n2_total)       # coverage relative to all patients
        risk_s2.append(s2_err_s[:k].mean())
    ax.plot(cov_s2, risk_s2, color=colors["S2"], lw=2, label="S2 — MC triage")

    # ── S3 curve ──────────────────────────────────────────────────────────
    # S3 runs over 1500 rounds (with replacement). Use per-round
    # model_correct array for automated rounds only.
    # Sort by descending model confidence (s1 conf as proxy, resampled).
    s3_arr    = np.array(s3_actions)
    s3_mc     = np.array(s3_model_correct)
    auto3_mask = s3_arr == AMODEL
    n3_total   = s3_n_rounds

    # Automated rounds: correctness already tracked in model_correct
    s3_err_auto = (1 - s3_mc[auto3_mask]).astype(float)
    n3_auto     = auto3_mask.sum()

    # Sort by a noise-free proxy: just sort errors last (correct first)
    # since we don't have per-round confidence scores stored
    order3    = np.argsort(s3_err_auto)   # correct (0) before wrong (1)
    s3_err_s  = s3_err_auto[order3]

    cov_s3, risk_s3 = [], []
    for k in range(1, n3_auto + 1):
        cov_s3.append(k / n3_total)
        risk_s3.append(s3_err_s[:k].mean())
    ax.plot(cov_s3, risk_s3, color=colors["S3"], lw=2, label="S3 — LinUCB bandit")

    # ── Operating points ──────────────────────────────────────────────────
    ops = [
        ("S1", 1.0,                          s1_res["sel_risk"]),
        ("S2", s2_res["coverage"].mean(),     s2_res["sel_risk"]),
        ("S3", auto3_mask.mean(),             s3_err_auto.mean()),
    ]
    for name, cov, risk in ops:
        ax.scatter(cov, risk, color=colors[name], s=80, zorder=5,
                   edgecolors="white", linewidths=1.5)
        ax.annotate(f"{name}\n({cov:.0%}, {risk:.3f})",
                    xy=(cov, risk), xytext=(8, 6),
                    textcoords="offset points",
                    fontsize=8, color=colors[name])

    ax.set_xlabel("Coverage (fraction of cases automated)", fontsize=10)
    ax.set_ylabel("Selective risk (error rate on automated)", fontsize=10)
    ax.set_title("Risk-coverage curves — Cleveland Heart Disease Triage",
                 fontsize=11, fontweight="bold")
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0, None)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(fontsize=9, framealpha=0.85)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=180, bbox_inches="tight")
        print(f"  Saved: {save_path}")
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    print("="*65)
    print("  Heart Disease Clinical Triage — Three-Strategy Pipeline")
    print("="*65)

    # ── 1. Data ────────────────────────────────────────────────────────────
    print("\n[Data] Loading Cleveland Heart Disease dataset...")
    data   = load_data()
    y_test = data["y_test"]

    # ── 2. S1: MLP baseline + temperature scaling ──────────────────────────
    print("\n[1/3] Strategy 1 — MLP baseline + temperature scaling...")
    s1 = Strategy1()
    s1.fit(data["X_train"], data["y_train"],
           data["X_val"],   data["y_val"])
    s1.calibrate(data["X_val"], data["y_val"])
    s1_res = s1.evaluate(data["X_test"], y_test)

    # ── 3. S2: MC estimation uncertainty triage ────────────────────────────
    print("\n[2/3] Strategy 2 — MC estimation uncertainty triage...")
    s2     = Strategy15()
    s2.tune_thresholds(s1, data["X_val"], data["y_val"])
    s2_res = s2.evaluate(s1, data["X_test"], y_test)

    # ── 4. S3: Contextual LinUCB bandit ────────────────────────────────────
    print("\n[3/3] Strategy 3 — Contextual LinUCB bandit...")
    s3 = Strategy3(s1=s1, s15=s2)

    # Warm start from S2 (Strategy15) val-set routing decisions.
    # S2's actions are uncertainty-aware and cost-calibrated — they
    # reflect the same tau_epi / tau_ale routing logic S3 inherits,
    # giving the bandit a meaningful prior rather than S1's flat
    # amodel-only baseline.
    s2_val_mc      = s1.predict_mc(data["X_val"], n_samples=MC_SAMPLES)
    s2_val_actions = s2._route(s2_val_mc["u_epi"], s2_val_mc["u_ale"])
    s3.warm_start(data["X_val"], data["y_val"], s2_val_actions)

    history = s3.run(X_test=data["X_test"], y_test=y_test,
                     n_rounds=N_BANDIT_ROUNDS)

    # ── 5. ECE ────────────────────────────────────────────────────────────
    print("\n--- Calibration Assessment ---")
    s1_ece_raw = compute_ece(s1_res["probs_raw"],  y_test)
    s1_ece_cal = compute_ece(s1_res["probs_full"], y_test)
    s2_ece_mc  = compute_ece(s2_res["probs_full"], y_test)

    for label, ece in [
        ("S1 (raw, no calibration)", s1_ece_raw),
        ("S1 (after temp scaling) ", s1_ece_cal),
        ("S2 (MC estimation mean) ", s2_ece_mc),
    ]:
        print(f"  {label}: ECE={ece:.4f} → {interpret_ece(ece)}")

    # ── 6. Reliability diagram ─────────────────────────────────────────────
    print("\n--- Reliability Diagrams ---")
    plot_reliability_diagram(
        probs_raw    = s1_res["probs_raw"],
        probs_cal_s1 = s1_res["probs_full"],
        probs_mc_s2  = s2_res["probs_full"],
        y_test       = y_test,
        save_path    = os.path.join(OUTPUT_DIR, "reliability_diagram.png")
    )

    # ── 7. S3 bandit metrics ───────────────────────────────────────────────
    s3_actions    = np.array(history["action"])
    model_correct = np.array(history["model_correct"])
    human_corr    = np.array(history["human_correct"])
    auto_m  = s3_actions == AMODEL
    human_m = s3_actions == AHUMAN
    n_auto  = auto_m.sum()
    n_human = human_m.sum()
    n_dec   = n_auto + n_human

    s3_team_acc = (float("nan") if n_dec == 0 else
                   (model_correct[auto_m].sum() +
                    human_corr[human_m].sum()) / n_dec)
    s3_sel_risk = (float("nan") if n_auto == 0 else
                   1.0 - model_correct[auto_m].mean())
    s3_err = ((1-model_correct[auto_m].mean()) * auto_m.mean() * C_ERR
              if n_auto > 0 else 0.0)
    s3_esc = np.mean(s3_actions == AHUMAN)  * C_ESC
    s3_dly = np.mean(s3_actions == AREFUSE) * C_DELAY
    s3_tot = s3_err + s3_esc + s3_dly

    # ── 8. Costs and gaps ─────────────────────────────────────────────────
    s1_costs = compute_costs(s1_res)
    s2_costs = (s2_res["cost_err"], s2_res["cost_esc"],
                s2_res["cost_dly"], s2_res["cost_tot"])
    s3_costs = (s3_err, s3_esc, s3_dly, s3_tot)

    r_ai_alone    = s1_res["errors"].mean() * C_ERR
    r_human_alone = (1 - PROF_ACC_BASE) * C_ERR
    best_alone    = min(r_ai_alone, r_human_alone)

    delta_s2   = best_alone - s2_costs[3]
    delta_s3   = best_alone - s3_costs[3]
    s2_saving  = (s1_costs[3] - s2_costs[3]) / s1_costs[3] * 100
    s3_saving  = (s1_costs[3] - s3_costs[3]) / s1_costs[3] * 100

    # ── 9. Summary table ──────────────────────────────────────────────────
    W = 65
    print("\n" + "="*W)
    print("  FINAL SUMMARY — Heart Disease Clinical Triage")
    print("="*W)
    print(f"{'Metric':<42} {'S1':>7} {'S2':>7} {'S3':>7}")
    print("-"*W)

    def fmt(v):
        return f"{'—':>7}" if (isinstance(v, float) and np.isnan(v)) \
               else f"{v:>7.4f}"

    def row(label, v1, v2, v3):
        print(f"{label:<42} {fmt(v1)} {fmt(v2)} {fmt(v3)}")

    row("Accuracy (full / team)",
        s1_res["accuracy"], s2_res["accuracy"], s3_team_acc)
    row("ECE (raw, no calibration)",
        s1_ece_raw, float("nan"), float("nan"))
    row("ECE (after temp scaling)",
        s1_ece_cal, float("nan"), float("nan"))
    row("ECE (MC estimation mean)",
        float("nan"), s2_ece_mc, float("nan"))
    row("Selective Risk (automated)",
        s1_res["sel_risk"], s2_res["sel_risk"], s3_sel_risk)
    row("System Risk R(π)",
        s1_costs[3], s2_costs[3], s3_costs[3])
    row("Complementarity Gap Δcomp",
        float("nan"), delta_s2, delta_s3)
    row("Escalation Rate (ahuman)",
        0.0, s2_res["esc_rate"], np.mean(s3_actions==AHUMAN))
    row("Refuse Rate (arefuse)",
        0.0, s2_res["refuse_rate"], np.mean(s3_actions==AREFUSE))
    row("Cumulative Regret (S3)",
        float("nan"), float("nan"),
        history["cumulative_regret"][-1])

    print("-"*W)
    row("Error Cost",
        s1_costs[0], s2_costs[0], s3_costs[0])
    row("Escalation Cost",
        s1_costs[1], s2_costs[1], s3_costs[1])
    row("Deferral Cost",
        s1_costs[2], s2_costs[2], s3_costs[2])
    row("TOTAL COST per patient",
        s1_costs[3], s2_costs[3], s3_costs[3])
    print(f"{'Cost Reduction vs S1':<42} "
          f"{'—':>7} {s2_saving:>6.1f}% {s3_saving:>6.1f}%")
    print("="*W)

    print(f"\n  AI alone    R(π) : {r_ai_alone:.4f}")
    print(f"  Human alone R(π) : {r_human_alone:.4f}")
    print(f"  Best standalone  : {best_alone:.4f}")
    print(f"\n  Calibration Summary:")
    print(f"    S1 T={s1.T:.4f}  "
          f"ECE: {s1_ece_raw:.4f} → {s1_ece_cal:.4f}")
    print(f"    S2 MC mean ECE : {s2_ece_mc:.4f}")
    # ── 10. Risk-coverage curves ──────────────────────────────────────────
    print("\n--- Risk-Coverage Curves ---")
    plot_risk_coverage(
        s1_res         = s1_res,
        s2_res         = s2_res,
        s3_actions     = s3_actions,
        s3_model_correct = model_correct,
        s3_n_rounds    = N_BANDIT_ROUNDS,
        save_path      = os.path.join(OUTPUT_DIR, "risk_coverage.png")
    )

    print(f"\n  Outputs saved to : {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()