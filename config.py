"""
config.py
─────────
Central configuration for Heart Disease clinical triage pipeline.

Task   : Binary classification — no disease (0) vs disease (1)
Dataset: UCI Cleveland Heart Disease (303 patients, 13 features)

Scenario
────────
A clinical decision support system triages cardiac patients under
latency constraints. Each patient record must be routed to one of:
    amodel  — automated diagnosis (fast, no physician time)
    ahuman  — escalate to cardiologist (reliable, expensive)
    arefuse — defer pending additional tests (e.g. stress test, echo)
"""

import os

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR   = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# ── Model ──────────────────────────────────────────────────────────────────────
INPUT_DIM    = 13      # 13 Cleveland features after preprocessing
HIDDEN_DIMS  = [64, 32]
DROPOUT_P    = 0.3     # dropout probability — enables MC dropout at inference
N_CLASSES    = 2

# ── Training ───────────────────────────────────────────────────────────────────
EPOCHS       = 100
LR           = 2e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE   = 32
RANDOM_SEED  = 42

# ── Cost parameters ────────────────────────────────────────────────────────────
C_ERR   = 1.0    # wrong automated diagnosis — patient harm
C_ESC   = 0.05   # escalate to cardiologist — consultation cost
C_DELAY = 0.20   # defer for additional tests — treatment delay cost

# ── Human accuracy (simulated cardiologist) ────────────────────────────────────
PROF_ACC_BASE = 0.84   # baseline cardiologist accuracy on heart disease
PROF_ACC_EPI  = 0.90   # high epistemic uncertainty — expert resolves ambiguity
PROF_ACC_ALE  = 0.78   # high aleatoric — even expert struggles on ambiguous cases

# ── Routing thresholds (initial — tuned on val set) ────────────────────────────
TAU_EPI = 0.10
TAU_ALE = 0.50

# ── MC Dropout ─────────────────────────────────────────────────────────────────
MC_SAMPLES = 50

# ── Action indices ─────────────────────────────────────────────────────────────
AMODEL  = 0
AHUMAN  = 1
AREFUSE = 2

# ── S4 Bandit ─────────────────────────────────────────────────────────────────
N_BANDIT_ROUNDS = 1500    # configured rounds (actual = min(this, len(test)))
PROF_CAPACITY   = 10      # max cardiologist reviews per period
LAMBDA_INIT     = 0.0     # initial shadow price
LAMBDA_STEP     = 0.15    # shadow price increment per overflow
LAMBDA_MAX      = 10.0    # cap on shadow price
HUMAN_BUDGET    = 0.10    # 10% of rounds = max human reviews

# ── Model save paths ──────────────────────────────────────────────────────────
S1_MODEL_PATH  = os.path.join(BASE_DIR, "mlp_s1.pt")
SCALER_PATH    = os.path.join(BASE_DIR, "scaler.pkl")
