# SCM Episodic Meta-LLM

> **Adaptive Supply Chain Coordination via LLM-Guided Multi-Agent Reinforcement Learning**

A two-phase hybrid framework that combines Heterogeneous-Agent PPO (HAPPO) with a Claude-powered episodic meta-controller to dynamically adjust per-agent cooperation weights (α) in a four-echelon serial supply chain modelled as a Dec-POMDP.

---

## Table of Contents

- [SCM Episodic Meta-LLM](#scm-episodic-meta-llm)
  - [Table of Contents](#table-of-contents)
  - [Overview](#overview)
  - [System Architecture](#system-architecture)
  - [How It Works](#how-it-works)
    - [Phase 1 — Universal Conditional Policy Training](#phase-1--universal-conditional-policy-training)
    - [Phase 2 — LLM Episodic Meta-Control](#phase-2--llm-episodic-meta-control)
  - [Supply Chain Topology](#supply-chain-topology)
  - [Key Concepts](#key-concepts)
  - [Folder Structure](#folder-structure)
  - [Installation](#installation)
  - [Running the Project](#running-the-project)
    - [Step 1 — Commit the pre-registered config (do this first, before any training)](#step-1--commit-the-pre-registered-config-do-this-first-before-any-training)
    - [Step 2 — Run Phase 1 training](#step-2--run-phase-1-training)
    - [Step 3 — Run the Stability Gate](#step-3--run-the-stability-gate)
    - [Step 4 — Run Phase 2 (warm-up + official evaluation)](#step-4--run-phase-2-warm-up--official-evaluation)
    - [Step 5 — Final evaluation (5 seeds × 50 traces)](#step-5--final-evaluation-5-seeds--50-traces)
  - [Configuration](#configuration)
  - [Baselines](#baselines)
  - [Evaluation \& Metrics](#evaluation--metrics)
  - [Experiment Tracking](#experiment-tracking)
  - [Results](#results)

---

## Overview

Managing a multi-echelon supply chain is hard. Each agent — Retailer, Warehouse, Distributor, Manufacturer — only sees its own inventory, backlog, and a partial view of upstream shipments. Demand is stochastic (Merton Jump Diffusion), lead times create delayed consequences, and optimizing locally often makes the global system worse (the bullwhip effect).

Classical approaches fix the cooperation incentive structure once and leave it there. This project asks: **what if a language model could watch the system's KPIs and continuously adjust how cooperative each agent should be — without ever retraining the RL policy?**

That is exactly what this framework does.

```
┌─────────────────────────────────────────────────────────────────┐
│                    Two-Phase Architecture                        │
│                                                                  │
│  Phase 1: Train GRUs on randomised α → Universal Policy         │
│           (LLM completely off)                                   │
│                        │                                         │
│                        ▼ Stability Gate (pre-registered)         │
│                        │                                         │
│  Phase 2: Freeze GRUs → LLM reads KPIs → Sets α per agent       │
│           (GRU weights never updated again)                      │
└─────────────────────────────────────────────────────────────────┘
```

---

## System Architecture

```
                        ┌──────────────────────────────┐
                        │      LLM Meta-Controller      │
                        │   (Claude Sonnet — Phase 2)   │
                        │                               │
                        │  Input A: Demand statistics   │
                        │  Input B: KPI summary         │
                        │  Input C: Last 3 block history│
                        │                               │
                        │  Output: α₁, α₂, α₃, α₄      │
                        └──────────────┬───────────────┘
                                       │  sets α (every 5 episodes)
                                       ▼
              ┌────────────────────────────────────────────┐
              │            Frozen GRU Actors               │
              │                                            │
              │  Agent 1       Agent 2       Agent 3       Agent 4  │
              │  Retailer      Warehouse     Distributor   Manufacturer
              │  obs_dim=8     obs_dim=8     obs_dim=8     obs_dim=8│
              │  [I,B,O,P×4,α] [I,B,O,P×4,α] ...                  │
              └────────────────────┬───────────────────────┘
                                   │ ordering decisions
                                   ▼
              ┌────────────────────────────────────────────┐
              │          Supply Chain Environment           │
              │                                            │
              │  Dec-POMDP · L=4 lead time · T=200 periods│
              │  Demand: Merton Jump Diffusion             │
              │  Cost: h=1 (holding) · b=1 (backlog)      │
              └────────────────────────────────────────────┘
                                   │
                                   ▼
                        KPIs: total cost, bullwhip ratio,
                              service level, per-agent costs,
                              recovery time, reward variance
```

---

## How It Works

### Phase 1 — Universal Conditional Policy Training

The goal of Phase 1 is to train GRU-based HAPPO agents on a **domain-randomised** cooperation weight α, so the resulting policy works correctly at any α value without retraining.

**Key design choices:**

| Decision | Detail |
|---|---|
| α sampling | Per-agent independent `U(0, 1)` at each episode reset |
| α in observation | Appended to **actor** obs only (dim 8); NOT in critic |
| Reward | `r = -α·Cᵢ - (1-α)·C_total` (MADRL Eq. 7) |
| Network | 2-layer GRU (hidden=128) → FC(128, ReLU) → Softmax |
| Training | HAPPO sequential update, 3M env steps, 5 parallel threads |

**Stability Gate** (mandatory before Phase 2):

The trained policy must pass a pre-registered set of thresholds evaluated on 100 hold-out traces before Phase 2 begins:

```
✓ Service level avg       ≥ 80%
✓ Bullwhip ratio avg      ≤ 3.0
✓ Cost vs base-stock      ≤ 1.20×
✓ Max backlog per agent   ≤ 500 units
✓ Traces passing          ≥ 45 of 50
✓ Service level at α=0    ≥ 75%   (policy must not collapse at extremes)
```

If the gate fails → train 500 more episodes → re-evaluate.

---

### Phase 2 — LLM Episodic Meta-Control

GRU weights are permanently frozen. The LLM (Claude Sonnet) acts as a block-level strategic advisor.

**Every 5 episodes (one block), the LLM:**

1. Receives **Input A** — demand statistics (mean, variance, skewness, kurtosis, spike count)
2. Receives **Input B** — KPI summary (total cost, bullwhip, service level, per-agent costs, trends)
3. Receives **Input C** — its last 3 blocks of decisions + actual outcomes
4. Outputs JSON with chain-of-thought reasoning + one α per agent

**α is applied with smoothing and hard caps:**
```python
applied_α = 0.8 × prev_α + 0.2 × clamp(llm_α, 0.05, 0.95)
max_change_per_block = 0.25
```

**Two sub-phases:**

```
Warm-Up (10 blocks × 5 episodes = 50 episodes)
  └── LLM writes one compiled_rule per block
  └── Rules accumulate into a domain rulebook

Official Evaluation (20 traces, frozen rulebook)
  └── LLM applies rulebook — no rule updates
  └── KPIs recorded here for paper results
```

---

## Supply Chain Topology

```
Customer Demand (Merton Jump Diffusion)
       │
       ▼
┌─────────────┐     orders      ┌─────────────┐     orders
│  Retailer   │ ─────────────▶ │  Warehouse  │ ──────────▶
│  Stage 1    │                 │  Stage 2    │
│  obs_dim=8  │ ◀─ shipments ─ │  obs_dim=8  │ ◀─ shipments
└─────────────┘   (L=4 delay)  └─────────────┘   (L=4 delay)

       orders                         orders
┌─────────────┐                 ┌──────────────────┐
│ Distributor │ ◀────────────── │  Manufacturer    │
│  Stage 3    │                 │  Stage 4         │
│  obs_dim=8  │ ──────────────▶ │  obs_dim=8       │
└─────────────┘   (L=4 delay)  └──────────────────┘
                                  (infinite raw material)
```

Each agent observes: `[Iᵢ, Bᵢ, O_{i-1}, P_{t-4}, P_{t-3}, P_{t-2}, P_{t-1}, αᵢ]`

---

## Key Concepts

| Concept | Description |
|---|---|
| **α (cooperation weight)** | Controls each agent's incentive: α=1 → self-interested, α=0 → fully cooperative |
| **Dec-POMDP** | Decentralized Partially Observable MDP — agents see only local state |
| **HAPPO** | Heterogeneous-Agent PPO with sequential update and monotonic improvement guarantee |
| **Bullwhip Effect** | Order variance amplification upstream; key metric this system targets |
| **Universal Policy** | Single GRU policy that works correctly at any α without retraining |
| **Stability Gate** | Pre-registered certification that the policy is safe for LLM meta-control |
| **Block** | 5-episode window over which KPIs are averaged before LLM is called |
| **Rulebook** | Compiled domain rules extracted from LLM warm-up; frozen before eval |
| **Merton JD** | Demand model with jump diffusion — fat tails, sudden spikes |

---

## Folder Structure

```
SCM_EPISODIC_META_LLM/
│
├── Episodic_Meta_LLM/              # Phase 2: LLM meta-controller
│   ├── prompt_builder.py           # Constructs Input A / B / C prompts
│   ├── llm_client.py               # Claude API wrapper
│   ├── response_parser.py          # JSON parsing + fallback handling
│   ├── alpha_controller.py         # Smoothing, capping, α update logic
│   └── rulebook.py                 # Warm-up rule extraction and freezing
│
├── MADRL/                          # Phase 1: HAPPO training (adapted from Liu et al.)
│   ├── algorithms/
│   │   ├── happo.py                # HAPPO sequential update + GAE
│   │   └── networks.py             # 2-layer GRU Actor + Centralized Critic
│   ├── config/
│   │   └── default_config.yaml     # Pre-registered config (commit before training)
│   ├── envs/
│   │   ├── supply_chain_env.py     # Core Dec-POMDP (4-echelon serial)
│   │   ├── demand_models.py        # Merton JD + Poisson demand
│   │   └── disruption_wrapper.py   # Disruption injection (mild / severe)
│   ├── runners/
│   │   └── episode_runner.py       # Rollout collection across parallel threads
│   ├── test_data/                  # Fixed hold-out traces for gate + eval
│   ├── tests/                      # Unit tests (mass conservation, KPI tracking, etc.)
│   ├── training/
│   │   ├── train_phase1.py         # Main Phase 1 training loop
│   │   ├── stability_gate.py       # Gate evaluation (pre-registered thresholds)
│   │   ├── run_phase2.py           # Phase 2 warm-up + official eval loop
│   │   └── evaluate.py             # Final 50-trace evaluation across 5 seeds
│   ├── utils/
│   │   ├── metrics.py              # KPI computation (bullwhip, service level, etc.)
│   │   ├── visualize.py            # Training curves, α trajectory plots
│   │   └── llm_trace_analysis.py   # Chain-of-thought trace logging
│   ├── config.py                   # Config loader
│   ├── README.md                   # MADRL sub-module readme
│   ├── requirements.txt            # Python dependencies
│   └── train_env.py                # Entry point for Phase 1 training
│
├── resources/                      # Project documentation
│   ├── 01_context.md               # Project context and architecture decisions
│   ├── 02_phase1_procedure.md      # Phase 1 detailed procedure
│   ├── 06_roadmap.md               # Full project roadmap and timeline
│   └── progress.md                 # Running progress log
│
├── test_data/                      # Top-level shared test traces
│
├── wandb/                          # Weights & Biases experiment logs
│   ├── offline-run-*/              # Offline training runs
│   └── run-*/                      # Online synced runs
│
├── .gitignore
├── .python-version                 # Python version pin
├── main.py                         # Top-level entry point
├── progress2.md                    # Phase 2 progress log
├── pyproject.toml                  # Project metadata and dependencies
└── README.md                       # This file
```

---

## Installation

**Requirements:** Python 3.10+, CUDA optional (CPU training supported)

```bash
# 1. Clone the repository
git clone https://github.com/your-org/SCM_EPISODIC_META_LLM.git
cd SCM_EPISODIC_META_LLM

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r MADRL/requirements.txt

# 4. Set your Anthropic API key (required for Phase 2)
export ANTHROPIC_API_KEY=your_key_here

# 5. (Optional) Set up Weights & Biases for experiment tracking
wandb login
```

---

## Running the Project

### Step 1 — Commit the pre-registered config (do this first, before any training)

```bash
git add MADRL/config/default_config.yaml
git commit -m "pre-register config — do not modify after this commit"
```

### Step 2 — Run Phase 1 training

```bash
python MADRL/training/train_phase1.py \
  --config MADRL/config/default_config.yaml \
  --seed 0
```

Training will run for 3M environment steps across 5 parallel threads. Expect convergence around episode 327 ± 35. Checkpoint saved automatically every 5 episodes.

### Step 3 — Run the Stability Gate

```bash
python MADRL/training/stability_gate.py \
  --checkpoint results/phase1/best_checkpoint.pt \
  --config MADRL/config/default_config.yaml
```

Output saved to `results/phase1_gate/gate_results.json`. Must pass before proceeding.

### Step 4 — Run Phase 2 (warm-up + official evaluation)

```bash
python MADRL/training/run_phase2.py \
  --checkpoint results/phase1/best_checkpoint.pt \
  --config MADRL/config/default_config.yaml
```

This runs 10 warm-up blocks (50 episodes), freezes the rulebook, then runs the official 20-trace evaluation. Outputs saved to `results/phase2/`.

### Step 5 — Final evaluation (5 seeds × 50 traces)

```bash
python MADRL/training/evaluate.py \
  --seeds 0 1 2 3 4 \
  --n_traces 50
```

---

## Configuration

All hyperparameters are sourced from the MADRL paper (Liu et al.) and pre-registered before training. Key values:

```yaml
environment:
  n_agents: 4
  episode_length: 200          # T=200 (Table G.1)
  lead_time: 4                 # L=4  (Table 1)
  holding_cost: 1              # h=1  (Table 1)
  backlog_cost: 1              # b=1  (Table 1)

demand:
  model: merton_jd
  mu: 5.0e-5                   # Table G.2 Serial
  sigma: 1.0e-2
  lambda: 15
  clip_min: 1
  clip_max: 40

happo:
  gru_num_layers: 2            # Table G.1
  gru_hidden: 128
  gamma: 0.95
  lr: 1.0e-4
  ppo_clip: 0.2
  entropy_coeff: 0.01
  num_env_steps: 3000000

phase2:
  block_size: 5                # episodes per LLM call
  warmup_blocks: 10            # 10 feedback cycles
  alpha_smoothing: 0.8
  alpha_max_change_per_block: 0.25
  llm_model: claude-sonnet-4-6
  llm_temperature: 0.3
```

---

## Baselines

Five pre-registered baselines are implemented and run on the same 20 evaluation traces:

| Baseline | File | Description |
|---|---|---|
| Centralized LP | `MADRL/baselines/centralized_lp.py` | Full-information upper bound (cvxpy) |
| Non-stationary base-stock | `MADRL/baselines/base_stock.py` | Classical heuristic |
| Fixed α=0.5 HAPPO | `MADRL/baselines/fixed_alpha.py` | MARL without any guidance |
| Rule-based α | `MADRL/baselines/rule_based_alpha.py` | `if bullwhip>2: upstream α-=0.1` |
| Random α | `MADRL/baselines/random_alpha.py` | Sanity check |

---

## Evaluation & Metrics

Six KPIs are tracked per evaluation block:

| Metric | Definition | Target |
|---|---|---|
| **Total Cost** | `Σ(h·I + b·B)` across all agents and periods | Minimize |
| **Bullwhip Ratio** | `Var(upstream orders) / Var(downstream demand)` | ≈ 1.0 |
| **Service Level** | `1 - (unmet demand / total demand)` | ≥ 80% |
| **Recovery Time** | Periods to return to pre-disruption cost level | Minimize |
| **Inter-Agent Reward Variance** | Variance of per-agent cumulative rewards | Minimize |
| **Cost vs Base-Stock** | Ratio of MARL cost to base-stock cost | ≤ 1.20 |

Primary comparison: **LLM+MARL vs rule-based α** on conflicting-signal scenarios (`bullwhip > 2.0 AND service_level < 0.85`). Statistical significance: paired t-test, p < 0.05.

---

## Experiment Tracking

All runs are logged to Weights & Biases. The `wandb/` directory contains both offline and online run artifacts. Key logged metrics per episode:

- Total cost (mean ± std across agents)
- Bullwhip ratio
- Service level
- Per-agent α values (Phase 2 only)
- LLM reasoning traces (Phase 2 only)
- Entropy and gradient norms (Phase 1 only)

To view offline runs:
```bash
wandb sync wandb/offline-run-*
```

---

## Results

Results are saved to:

```
results/
├── phase1_gate/
│   └── gate_results.json          # Stability gate pass/fail + per-metric scores
├── phase2_warmup/
│   └── warmup_history.json        # LLM decisions + outcomes across 10 warm-up blocks
├── phase2_rulebook/
│   └── llm_rulebook.json          # Frozen domain rules extracted after warm-up
└── final_evaluation/
    ├── main_table.csv             # Mean ± 95% CI across 5 seeds × 50 traces
    └── llm_traces/                # Full chain-of-thought logs per eval trace
```

Final paper numbers are reported as **mean ± 95% CI** across 5 training seeds × 50 hold-out evaluation traces.