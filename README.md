# causal-tipping-audit

<p>
  <a href="https://github.com/zuhalsicim/causal-tipping-audit/actions/workflows/ci.yml"><img src="https://github.com/zuhalsicim/causal-tipping-audit/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://codecov.io/gh/zuhalsicim/causal-tipping-audit"><img src="https://codecov.io/gh/zuhalsicim/causal-tipping-audit/graph/badge.svg" alt="Codecov"></a>
  <a href="https://codespaces.new/zuhalsicim/causal-tipping-audit"><img src="https://img.shields.io/badge/Open_in-GitHub_Codespaces-black?logo=github" alt="Open in GitHub Codespaces"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
</p>

Empirical audit of how numerical integrators and IEEE-754 floating-point precision alter rate-induced tipping boundaries, degrade Critical Slowing Down (CSD) early-warning detectors, and hallucinate reverse causal edges in strictly unidirectional dynamical systems.

Interactive explorer: [Blackwell sm_120 Precision Atlas](https://zuhalsicimkaradavut.com/blackwell-atlas/) · Raw GPU dataset: [ZuhalSicim/blackwell-sciml-precision-bench](https://huggingface.co/datasets/ZuhalSicim/blackwell-sciml-precision-bench)

![Precision and integrator failure modes in tipping points and causal discovery](docs/causal_tipping_summary.svg)

## 1. Rate-Induced Voltage Collapse (`R-Tipping`) on the Ritchie et al. (2023) 3-Bus Power Grid

Sweeping `101` reactive-power ramp rates `r` in `[30, 130]` (`Q_shift = 4.5`, strictly below the static fold at `5.34`) across integrators and precisions ([results/audit_summary.json](results/audit_summary.json)):

| Integrator & Precision | Step `dt` | Critical Ramp Rate `r_crit` | Collapsed Ramps (`/101`) | False Safe (Missed Blackouts) | False Collapse |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `RK4 fp64` (reference) | `5e-4` | `51.0` | `80` | `0` | `0` |
| `RK4 fp32` | `5e-4` | `51.0` | `80` | `0` | `0` |
| `RK4 fp16` | `5e-4` | `53.0` | `78` | `2` | `0` |
| `RK4 bf16` | `5e-4` | `54.0` | `76` | `4` | `0` |
| `RK4 fp64` (10x coarser) | `5e-3` | `51.0` | `80` | `0` | `0` |
| `Euler fp64` | `5e-4` | `50.0` | `81` | `0` | `1` |
| `Euler fp64` | `2e-3` | `48.0` | `83` | `0` | `3` |
| `Euler fp64` | `5e-3` | **`74.0` (`+45%`)** | `57` | **`23`** | `0` |

Explicit Euler shows a non-monotonic error reversal: it first shifts `r_crit` downward (`51 -> 48`, producing false alarms) and then flips sign at `dt = 5e-3` (`r_crit = 74`, falsely declaring `23` collapsing ramps safe), at a step size where 4th-order Runge-Kutta still matches the reference exactly.

## 2. Critical Slowing Down Early-Warning AUROC Under a Kelvin Baseline (`T_0 = 288.15 K`)

Simulating `32` approaching-bifurcation trajectories against `32` stable-null trajectories (`2,400` steps each, `sigma = 1.2e-4 K`) around `288.15 K` and scoring rolling lag-1 autocorrelation (`AR1`) and rolling variance Kendall's tau by Mann-Whitney AUROC:

| Storage & Precision Mode | `AUROC(AR1)` | `AUROC(Var)` | Mean Unique States (`/2400`) | Frozen Trajectories |
| :--- | :---: | :---: | :---: | :---: |
| `fp64_kelvin` (reference) | `0.852` | `0.856` | `2400.0` | `0/32` |
| `fp32_perturbation` (`dT = T - T_0`) | **`0.852`** | **`0.856`** | **`2400.0`** | `0/32` |
| `fp32_kelvin_raw` | `0.617` | `0.589` | `48.3` | `0/32` |
| `fp16_kelvin_raw` | `0.500` | `0.500` | `1.0` | `32/32` |
| `bf16_kelvin_raw` | `0.500` | `0.500` | `1.0` | `32/32` |

Storing raw Kelvin temperatures in `float32` compresses `2,400` continuous steps onto `48.3` ULP rungs and drops variance AUROC by `26.7` points (`0.856 -> 0.589`). Storing the anomaly `dT = T - T_0` in `float32` recovers exact `float64` AUROC.

## 3. ULP-Asymmetry Causal Reversal (`Y -> X` Hallucination on Strictly Unidirectional `X -> Y`)

Consider a strictly unidirectional physical pair `X -> Y` with zero feedback (`c_{Y->X} = 0`, `20,000` steps). When the causal driver `X` is stored in absolute physical units (`288.15 K` or `101,325 Pa`) while the downstream response `Y` is centered near zero, ULP quantization rounds off sub-ULP bits of `X_{t-1}` that remain encoded inside `Y_{t-1}`. Both OLS Granger causality (`lag = 3`) and lag-1 partial correlation then use `Y_{t-1}` to predict `X_t`, fabricating a statistically strong reverse arrow `Y -> X`:

| Representation | `ulp(X_0) / sigma_X` | Granger `F(X -> Y)` | False Reverse `F(Y -> X)` | Lag-1 Partial Corr `Y -> X` |
| :--- | :---: | :---: | :---: | :---: |
| `fp64` absolute (`T_0 = 288.15 K`) | `0.00` | `49,226.2` | `1.35` (null) | `-0.0082` |
| `fp32` anomaly (`dX = X - T_0`, `Y`) | `0.00` | `49,226.2` | `1.35` (null) | `-0.0082` |
| `fp32` absolute pressure (`101,325 Pa`, `sigma = 0.004 Pa`) | `1.95` | `14,681.5` | **`18.63`** (`p < 1e-11`) | `+0.0150` |
| `fp16` absolute Kelvin (`288.15 K`, `sigma = 0.05 K`) | `5.00` | `3,051.2` | **`313.82`** (`p < 1e-195`) | **`+0.1566`** |
| `bf16` absolute Kelvin (`288.15 K`, `sigma = 0.40 K`) | `5.00` | `3,021.6` | **`353.30`** (`p < 1e-210`) | **`+0.1566`** |
| `bf16` anomaly (`dX = X - T_0`, `sigma = 0.40 K`) | `0.00` | `49,121.9` | **`1.41`** (null) | `-0.0082` |

Simply centering the driver `dX = X - T_0` before casting to `bfloat16` eliminates the false reverse edge (`F(Y -> X): 353.30 -> 1.41`) and restores forward causal signal strength by `16x`.

## 4. Blackwell `sm_120` `10,100`-Trajectory Stochastic `R-Tipping` Ensemble (`15.1M` Steps)

Batched PyTorch CUDA rollout of `101` ramp rates (`r` in `[30, 130]`) x `100` Monte Carlo noise realizations (`10,100` simultaneous stochastic Ritchie 3-bus power-grid trajectories, `1,499` steps at `dt = 0.001`) on an `NVIDIA RTX PRO 6000 Blackwell Server Edition MIG 2g.48gb` (`sm_120`, `PyTorch 2.13.0+cu130`, raw results in [results/blackwell_sm120_10k_rtipping.json](results/blackwell_sm120_10k_rtipping.json)):

| Precision | Wall Time (`15.1M` traj-steps) | `r_50` Collapse Rate | Mean Collapse Prob | Max Abs Prob Err vs `fp64` | False-Safe Ramps (`P >= 0.5 -> < 0.5`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fp64` | `4.04 s` (`3.75M/s`) | `51.0` | `0.7921` | `0.00` | `0` |
| `fp32` | `4.18 s` (`3.62M/s`) | `51.0` | `0.7921` | **`0.00`** | **`0`** |
| `fp16` | `4.13 s` (`3.66M/s`) | `51.0` | `0.7963` | `0.49` | `0` |
| `bf16` | `4.33 s` (`3.50M/s`) | **`57.0`** | **`0.6754`** | **`1.00`** | **`12`** |

Because kernel launch overhead dominates a 4-variable ODE state, `bf16` yields no speedup over `fp64`/`fp32` (`4.33 s` vs `4.04 s`) while shifting `r_50` from `51` to `57` and flipping `12` collapsing ramp rates (`11.7` percentage points of mean collapse probability, up to `1.00` absolute probability error) into false-safe predictions.

## Running Locally

```bash
pip install -e ".[dev]"
python scripts/run_audit.py
ruff check .
mypy --strict src
pytest -v
```

## Scope and Limits

The causal reversal experiment uses a linear-Gaussian AR(1) pair so the exact ground-truth conditional independence `X_t _|_ Y_{t-1} | X_{t-1}` holds analytically without confounding or nonlinear chaos; nonlinear PCMCI/transfer-entropy estimators on real climate reanalysis may also exhibit temporal aggregation and unobserved confounding effects beyond floating-point ULP asymmetry.
