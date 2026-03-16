# AI/ML Football Play-Caller

A **risk-adjusted, sequence-aware AI football play-caller** that recommends optimal play calls using the **RACV (Risk-Adjusted Contextual Value)** metric.

```
RACV = α · E[value | context] − β · CVaR_τ(value | context) + γ · UnpredictabilityBonus
```

Unlike EPA-based approaches, RACV accounts for play-call history, penalizes catastrophic downside (turnovers, big sacks), and rewards strategic unpredictability.

## Architecture

```
Game State + Play History ──► LSTM Context Encoder ──► Context Vector
                                                           │
Candidate Play Type ────────────────────────────────────────┤
                                                           ▼
                                                   Outcome Predictor
                                                   (Quantile Regression)
                                                           │
                                                           ▼
                                                   RACV Optimizer
                                                           │
                                                           ▼
                                                   Play Recommendation
```

**Three modules:**
1. **Context Encoder** — 2-layer LSTM encodes the last 10 plays in a drive into a dense context vector
2. **Outcome Predictor** — For each candidate play, predicts yards gained distribution (9 quantiles), P(turnover), P(first down), P(touchdown)
3. **RACV Optimizer** — Scores candidates using the risk-adjusted metric and recommends the best play

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (downloads NFL data on first run, ~3 seasons)
python train.py

# 3. Evaluate against real games
python evaluate.py

# 4. Interactive demo — enter a game situation, get a play call
python demo.py
```

## Coaching Styles

The RACV coefficients (α, β, γ) control the AI's personality:

| Style        | α   | β   | γ   | Description                             |
|-------------|-----|-----|-----|-----------------------------------------|
| Balanced     | 1.0 | 0.5 | 0.2 | Default — even tradeoff                 |
| Aggressive   | 1.5 | 0.2 | 0.1 | Maximize upside, tolerate risk          |
| Conservative | 0.5 | 1.0 | 0.1 | Minimize disasters, protect the lead    |
| Deceptive    | 0.8 | 0.4 | 0.6 | Prioritize unpredictability             |

## Data

Uses **nfl_data_py** (open-source NFL play-by-play data, 1999–present). No paid APIs required. Data is cached locally after the first download.

Play types (medium granularity):
- Inside Run
- Outside Run
- Short Pass
- Deep Pass

## Project Structure

```
├── config.py               # All configuration (data, model, RACV, training)
├── train.py                # Training entry point
├── evaluate.py             # Backtesting & evaluation
├── demo.py                 # Interactive play-calling demo
├── src/
│   ├── data_pipeline.py    # NFL data loading, feature engineering, dataset
│   ├── models.py           # LSTM encoder + outcome predictor
│   └── racv.py             # RACV metric computation
├── checkpoints/            # Saved model weights
├── data/                   # Cached processed data
└── PROJECT_PLAN.md         # Full research & design document
```

## What's Next (Post-MVP)

- **Transformer encoder** for full-game (not just drive-level) context
- **RL agent** (PPO) for multi-step lookahead on critical drives
- **Opponent modeling** — adjust recommendations based on defensive tendencies
- **Finer play granularity** — screen passes, play-action, RPOs
- **Visualization dashboard** with Plotly
- **Inverse optimization** to learn risk preferences from specific coaching staffs
