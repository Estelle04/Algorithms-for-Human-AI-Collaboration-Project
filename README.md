# Heart Disease Clinical Triage Pipeline

Binary classification: no disease (0) vs disease (1)
Dataset: UCI Cleveland Heart Disease (303 patients, 13 features)
Model: MLP with Dropout (enables true MC dropout uncertainty)

## Run order

```bash
pip install -r requirements.txt

# 1. Download and prepare data
python prepare_heart.py

# 2. Run full pipeline (trains S1 and S3 automatically)
python main.py
```

## File structure

| File | Purpose |
|---|---|
| `config.py` | All hyperparameters and paths |
| `prepare_heart.py` | Download and split Cleveland dataset |
| `data_utils.py` | Load CSV splits, standardise features |
| `model.py` | MLPClassifier (S1) and MLPJoint (S3) architectures |
| `strategy1.py` | Full automation baseline (S1) |
| `strategy1_5.py` | MC dropout uncertainty triage (S2) |
| `strategy2.py` | Joint OvA + conformal guardrail (S3) |
| `conformal.py` | Split conformal predictor |
| `main.py` | Full pipeline orchestration |


## Cost structure
- C_err   = 1.0  (wrong automated diagnosis — patient harm)
- C_esc   = 0.10 (escalate to cardiologist — consultation cost)
- C_delay = 0.20 (defer for additional tests — treatment delay)
