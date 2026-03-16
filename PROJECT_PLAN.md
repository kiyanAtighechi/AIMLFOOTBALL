# AI/ML Football Coach — Project Plan

## 1. Research Landscape

### 1.1 The EPA Problem (Why We Need Something Better)

**Expected Points Added (EPA)** is the standard metric in football analytics. It measures
how much a single play changes the expected points for the offense based on down, distance,
field position, and score. But EPA has critical blind spots:

- **Memoryless**: EPA treats every play as independent. It does not know that you just ran
  the ball 3 times in a row, or that your last pass was intercepted. Real football is
  deeply sequential.
- **No opponent modeling**: EPA doesn't account for how the defense is adjusting to your
  tendencies.
- **Risk-neutral**: EPA maximizes *expected value* — it doesn't distinguish between a play
  with a safe +2 EPA and a play that's +10 EPA half the time and -6 EPA the other half.
  Coaches inherently care about variance and tail risk.
- **Context-blind**: Doesn't factor in time remaining, timeouts, score differential, or
  game-script pressure in a nuanced way.

### 1.2 Key Research Papers

We identified **six foundational papers/projects** that inform our approach:

| # | Paper / Project | Key Idea | Limitation |
|---|----------------|-----------|------------|
| 1 | **Biro & Walker (2022)** — "A Reinforcement Learning Based Approach to Play Calling in Football" (arXiv:2103.06939, JQAS 2022) | Frames play-calling as an MDP. Uses expected utility maximization + law of large numbers to optimize single-play decisions. | Optimizes at the single-play level; risk-neutral; doesn't model play sequences or opponent adaptation. |
| 2 | **Sandholtz et al. (2024)** — "Learning Risk Preferences in MDPs: Fourth Down Decision in the NFL" (arXiv:2309.00756, Annals of Applied Statistics 2024) | Uses **inverse optimization** to infer coaches' hidden risk preferences. Models fourth-down decisions as an MDP with quantile-based risk measures. Finds coaches optimize low quantiles (conservative). | Only addresses the fourth-down decision, not full-game play-calling. Descriptive (explains coach behavior) rather than prescriptive (optimizes it). |
| 3 | **Ötting (2020)** — "Predicting Play Calls in the NFL Using Hidden Markov Models" (arXiv:2003.10791) | Uses HMMs to model sequential play-calling. Achieves 71.5% out-of-sample accuracy. Shows a hidden "state" (team tendency to pass/run) drives play sequences. | Predictive model, not an optimization framework. Doesn't prescribe what *should* be called. |
| 4 | **StratFormer** (Chaineau) — Transformer model for NFL strategy | Uses transformer architecture on player tracking data to understand offensive strategy from how players move, not just play-by-play stats. | Requires Next Gen Stats tracking data (limited public availability). Focused on play recognition, not play-calling optimization. |
| 5 | **MIT Thesis** — ML for NFL play prediction | Team-specific models achieve 86% play-prediction accuracy. Shows less-predictable offenses perform better. | Defensive prediction tool, not an offensive optimization engine. |
| 6 | **Weighted EPA (WEPA)** — Robby Greer / nfelo | Adjusts EPA by weighting play types differently — discounts random events (fumble recoveries), overweights predictive plays. 14% improvement over raw EPA. | Still a *metric*, not a decision-making framework. Backward-looking evaluation, not forward-looking optimization. |

### 1.3 Key Insight From the Literature

The gap in the literature is clear:

> **No existing system combines (a) sequential/contextual play-calling optimization with
> (b) an explicit risk-adjusted objective function and (c) opponent tendency modeling.**

- Paper 1 (Biro) gives us the MDP framework but is risk-neutral and memoryless.
- Paper 2 (Sandholtz) gives us the risk-adjustment idea but only for one decision type.
- Paper 3 (Ötting) gives us the sequential modeling but only for prediction, not optimization.
- Paper 5 (MIT) confirms that unpredictability itself has value.

Our project should unify all of these.

---

## 2. Project Definition

### 2.1 What We're Building

**A risk-adjusted, sequence-aware AI football play-caller** that:

1. Takes in the full game state (down, distance, field position, score, time, timeouts)
   **plus** the sequence of recent plays (what was called, what happened)
2. Recommends the next play-call category (run/pass, play type, direction)
3. Optimizes for a **risk-adjusted metric** — not raw EPA, but something that accounts
   for variance, tail risk, and the strategic value of unpredictability

### 2.2 The Risk-Adjusted Metric: **RACV (Risk-Adjusted Contextual Value)**

We define a custom objective that blends multiple signals:

```
RACV = α · E[EPA | context] - β · CVaR_τ(EPA | context) + γ · Unpredictability_Bonus
```

Where:
- **E[EPA | context]**: Expected EPA given the full sequential game context
  (not just the current down/distance — includes play history)
- **CVaR_τ(EPA | context)**: Conditional Value at Risk at quantile τ — the average
  EPA in the worst τ% of outcomes. This penalizes plays with catastrophic downside
  (interceptions, fumbles, big sacks).
- **Unpredictability Bonus**: A term that rewards play-call diversity and penalizes
  predictability. Derived from the entropy of the play distribution relative to what
  the defense would expect (informed by Paper 3 / Paper 5's findings that
  unpredictability → offensive success).
- **α, β, γ**: Tunable coefficients that let you dial the "coaching personality" —
  aggressive (high α, low β), conservative (low α, high β), or deceptive (high γ).

### 2.3 Why This Metric Is Better Than EPA

| Factor | EPA | RACV |
|--------|-----|------|
| Accounts for play history | No | Yes (sequence model) |
| Penalizes catastrophic outcomes | No | Yes (CVaR term) |
| Rewards unpredictability | No | Yes (entropy bonus) |
| Adapts to game script (score/time) | Partially | Yes (full context) |
| Tunable risk profile | No | Yes (α, β, γ) |
| Opponent modeling | No | Yes (via prediction model) |

---

## 3. Architecture: Hybrid Model Design

The system has **three interconnected components**:

```
┌─────────────────────────────────────────────────────────────────┐
│                        GAME STATE INPUT                         │
│  (down, distance, field_pos, score, time, timeouts, weather)    │
│  + Play History Sequence (last N plays: type, result, EPA)      │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│              MODULE 1: CONTEXT ENCODER (Deep Learning)          │
│                                                                 │
│  Transformer / LSTM that encodes the play sequence + game       │
│  state into a rich context embedding. This is the "memory"      │
│  that knows what happened earlier in the drive/game.            │
│                                                                 │
│  Input:  Sequence of (play_type, result, game_state) tuples     │
│  Output: Context vector h_t ∈ R^d                               │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│          MODULE 2: OUTCOME DISTRIBUTION MODEL (ML/DL)           │
│                                                                 │
│  For each candidate play-call, predicts the FULL distribution   │
│  of outcomes (yards gained, turnover probability, penalty       │
│  probability, etc.) conditioned on context.                     │
│                                                                 │
│  Architecture: Mixture Density Network or Quantile Regression   │
│  Input:  (h_t, candidate_play)                                  │
│  Output: P(yards | context, play), P(turnover | context, play)  │
└───────────────────────────┬─────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│        MODULE 3: RISK-ADJUSTED OPTIMIZER (RL / Decision)        │
│                                                                 │
│  Takes the predicted outcome distributions for all candidate    │
│  plays, evaluates them under the RACV objective, and selects    │
│  the optimal play.                                              │
│                                                                 │
│  Can be:                                                        │
│  (a) Direct optimization over the RACV formula                  │
│  (b) A trained RL policy (PPO/DQN) with RACV as reward          │
│  (c) Hybrid: RL for multi-step lookahead + RACV for scoring     │
│                                                                 │
│  Input:  Outcome distributions for all candidate plays          │
│  Output: Recommended play-call + confidence + risk breakdown    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 4. Data Sources

### 4.1 Primary: nflverse / nfl_data_py (Python)

- **Play-by-play data**: 372 columns per play, 1999–present
- Includes: EPA, WPA, down, distance, score, time, play type, play result,
  air yards, yards after catch, personnel groupings, and much more
- Free, open-source, updated weekly during the season
- Python access via `nfl_data_py` package

### 4.2 Secondary (if available)

- **NFL Next Gen Stats**: Player tracking data (x, y coordinates at 10 Hz).
  Limited public availability but some released for Big Data Bowl competitions.
- **Pro Football Focus (PFF)**: Grades and advanced metrics. Paid.
- **Weather data**: Available through nflverse or external APIs.

### 4.3 What We Can Build With Public Data Alone

With `nfl_data_py`, we have everything needed for Modules 1–3:
- Full play sequences within drives and games
- EPA and WPA for every play
- Play type classifications (run/pass, play action, screen, etc.)
- Personnel groupings and formation data
- Situational context (down, distance, field position, score, time, timeouts)

---

## 5. Development Phases

### Phase 1: Data Pipeline & Exploration (Week 1–2)
- Set up Python project structure
- Build data ingestion pipeline using `nfl_data_py`
- Exploratory data analysis: play distributions, EPA by context, sequential patterns
- Feature engineering: encode play sequences, build game-state features
- Establish train/val/test splits (by season, to prevent leakage)

### Phase 2: Context Encoder — Sequence Model (Week 3–4)
- Build the play-sequence encoder (Transformer or LSTM)
- Train on play-sequence → next-play-outcome prediction as pretraining task
- Validate that the encoder captures meaningful sequential patterns
  (e.g., running 3x in a row changes the distribution of the next play's outcome)

### Phase 3: Outcome Distribution Model (Week 5–6)
- Build the outcome predictor conditioned on context embedding + play call
- Use Mixture Density Networks or Quantile Regression to predict full distributions
- Evaluate calibration: are the predicted distributions accurate?
- Key outputs: P(yards), P(first_down), P(turnover), P(touchdown) per candidate play

### Phase 4: RACV Metric & Optimizer (Week 7–8)
- Implement the RACV scoring function
- Build the play-selection optimizer (start with direct optimization over RACV)
- Optionally train an RL agent (PPO) with RACV-shaped rewards for multi-step lookahead
- Implement the unpredictability bonus using opponent prediction models

### Phase 5: Evaluation & Iteration (Week 9–10)
- Backtest against real NFL games: "what would our coach have called?"
- Compare RACV-optimal calls vs actual coach calls vs EPA-optimal calls
- Measure drive success rate, scoring rate, turnover rate
- Tune α, β, γ for different "coaching personalities"
- Build visualization dashboard

---

## 6. Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.11+ |
| Data | `nfl_data_py`, pandas, polars |
| Deep Learning | PyTorch |
| Sequence Models | Transformer (custom) or PyTorch LSTM |
| Distribution Modeling | Mixture Density Networks (PyTorch) |
| RL (optional) | Stable-Baselines3 or CleanRL |
| Risk Metrics | Custom CVaR implementation |
| Experiment Tracking | Weights & Biases or MLflow |
| Visualization | matplotlib, plotly |
| Notebooks | Jupyter (for EDA) |

---

## 7. Key Design Decisions to Make

1. **Sequence model architecture**: Transformer vs LSTM vs hybrid?
   - Transformers handle long-range dependencies better (full-game context)
   - LSTMs are simpler and may suffice for drive-level sequences
   - **Recommendation**: Start with LSTM for drives, upgrade to Transformer for full-game

2. **Play-call granularity**: What level of play classification?
   - Coarse: run / pass (2 classes)
   - Medium: inside run / outside run / short pass / deep pass / screen / play action (6-8)
   - Fine: specific play concepts (dozens)
   - **Recommendation**: Start medium, refine based on data support

3. **Lookahead depth**: Single-play optimization or multi-step?
   - Single-play: simpler, faster, sufficient for most situations
   - Multi-step: better for end-of-half/game situations, fourth-down chains
   - **Recommendation**: Start single-play, add multi-step via RL for critical situations

4. **Risk parameter tuning**: How to set α, β, γ?
   - Option A: Learn from successful coaches (inverse optimization, a la Sandholtz)
   - Option B: Optimize for win rate in simulation
   - Option C: Let the user configure (interactive coaching tool)
   - **Recommendation**: All three — learn defaults from data, optimize via simulation,
     expose as user controls

---

## 8. References

1. Biro, P. & Walker, S.G. (2022). "A Reinforcement Learning Based Approach to Play
   Calling in Football." *JQAS*, 18(2), 97-112. arXiv:2103.06939

2. Sandholtz, N., Wu, L., Puterman, M., & Chan, T.C.Y. (2024). "Learning Risk
   Preferences in Markov Decision Processes: An Application to the Fourth Down Decision
   in the NFL." *Annals of Applied Statistics*, 18(4), 3205-3228. arXiv:2309.00756

3. Ötting, M. (2020). "Predicting Play Calls in the NFL Using Hidden Markov Models."
   arXiv:2003.10791

4. Chaineau, S. "StratFormer: Transformer model for NFL strategy analysis."
   github.com/samchaineau/StratFormer

5. Greer, R. "Weighted EPA (WEPA) Methodology & Performance." nfeloapp.com

6. nflverse / nfl_data_py. "Python code for working with NFL play-by-play data."
   github.com/nflverse/nfl_data_py
