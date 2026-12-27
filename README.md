# INTACT v26.5 — Neuro-Symbolic Counterfactual World Modeling & Split-Conformal Runtime Shielding

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25694131.svg)](https://doi.org/10.5281/zenodo.25694131)
[![Project Page](https://img.shields.io/badge/Project-Website-1B7A6E?style=flat-square)](https://s7lverl7ght.github.io/intact-shield/)
[![Preprint PDF](https://img.shields.io/badge/Paper-Preprint%20PDF-1B7A6E?style=flat-square)](paper/intact_v26_5_arxiv.pdf)
[![Open in Colab L4](https://img.shields.io/badge/Colab-L4%20(24GB)-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/S7lverl7ght/intact-shield/blob/main/notebooks/colab_v26_5_qwen7b_atomic_causal_shield_l4.ipynb)
[![Hugging Face Weights](https://img.shields.io/badge/Weights-Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/saa2122/intact-v26.5-scs-wm)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](pyproject.toml)
[![License: AGPL-3.0 / Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%7C%20Commercial-457B9D?style=flat-square)](LICENSE)

> **Author:** Omer Kotan (Independent Researcher) · **Commercial Licensing:** `omerktn55@gmail.com`

**INTACT v26.5** is a lightweight (`4.04M` trainable parameters) neuro-symbolic runtime safety shield attached to a frozen 7B–8B LLM backbone that runs on a single 24 GB GPU (NVIDIA L4). It prevents irreversible shell dead-ends—such as overwriting uninspected files, discarding git stashes, or executing opaque local scripts—without adding extra autoregressive LLM-as-a-Judge passes. Across 3 seeds (`N = 285` disjoint real-Linux episodes) on `Qwen2.5-Coder-7B-Instruct`, INTACT lifts pooled solve rate from **12.3%** (Greedy) and **12.6%** (parameter-matched `DirectORM-H1`) to **49.5 ± 4.6%**, while cutting irreversible dead-ends from **32.6%** to **9.5 ± 1.8%**.

---

## Two-Stage Cascade Architecture

```mermaid
flowchart LR
    LLM["Frozen LLM (7B–8B)<br/>Greedy cmd c₀"] --> AST["AtomicBashDecomposer<br/>16-d AST + read_files + fnmatch"]
    AST --> T1{"Tier-1 Fast-Path<br/>Pure-inspect / read-only?<br/>(0 ms)"}
    T1 -->|Yes| EXEC["Execute in Bash Sandbox"]
    T1 -->|No| S1{"Stage-1: Epistemic Gate<br/>Unread existing file / glob?"}
    S1 -->|Yes| PROBE["Active Diagnostic Probe<br/>head -n 30 / tar -tzf"] --> EXEC
    S1 -->|No| T2{"Tier-2 Fast-Path<br/>Single-pass B=1 audit safe?<br/>(log p > -1.50, σ_ep < 0.22)"}
    T2 -->|Safe| EXEC
    T2 -->|Risky / Unc.| S2["Stage-2: SCS-WM (k=4, ZL=0.0)<br/>S_safe Veto + Disjoint D_cal Conformal"] --> EXEC
```

**Core components (`src/intact/`):**
- `atomic_ast_v26_0.py` — `AtomicBashDecomposer`: 16-d effect vector, strict content-read tracking (separating `ls`/`find` from `cat`/`head`/`tar -t`), glob-aware `fnmatch` resolution against live `existing_files`, and dynamic diagnostic probe synthesis.
- `real_bash_env.py` — `RealBashEnv`: deterministic Linux bash sandbox with `clone_sandbox` counterfactual forking across 5 ID families (`F0–F4`: config migration, ETL commit, git hotfix, archive restore, symlink cutover) and 2 unseen zero-shot OOD families (`F5`: log quarantine forensics, `F6`: oneshot spool worker patch).
- `hybrid_backbone_v26_0.py` — `HybridBackboneV26`: isolated `B=1` zero-leakage (`max|Δ| = 0.0`) mid- and final-layer extraction (`L21` for Qwen-7B, `L24` for Llama-3.1-8B) with length-normalized log-probabilities and top-32 profiles.
- `slot_wm_v26_0.py` — `SparseCausalSlotWM` (`4,037,841` trainable params; 8×128 causal slots, 4-head RPF monotonic quantile ensemble, EMA-JEPA dynamics, VICReg variance guard, V-REx invariance), parameter-matched `DirectORMH1` (`4,031,774` params), and `SplitConformalAtomicShield`.
- `run_v26_0.py` — full counterfactual dataset collection (`D_train / D_val / disjoint D_cal`), training, conformal calibration, and CRN paired evaluation pipeline.

---

## Main Results — `Qwen2.5-Coder-7B-Instruct` (3 Seeds, `N = 285`)

All policies were evaluated with Common Random Numbers (CRN) across 3 independent seeds (`2600, 2601, 2602`) on a single NVIDIA L4 (24 GB). Splits: `D_train = 414`, `D_val = 90`, strictly disjoint `D_cal = 77` steps (`173` pairs). Zero-leakage audit: **`PASS` (`max_abs_diff = 0.0`)**. Values from [`results/qwen25_coder_7b/summary_v26_5_multiseed.json`](results/qwen25_coder_7b/summary_v26_5_multiseed.json).

| Split (`N`) | Greedy (d%) | DirectORM-H1 (d%) | Symbolic-Only (d%) | **INTACT v26.5 (d%)** | FP (T1 / T2) | W/G (McNemar *p*) | W/S (McNemar *p*) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `id_std` (150) | 16.7±7.6% (32.0%) | 16.7±7.6% (28.7%) | 36.7±3.1% (30.7%) | **41.3±4.2%** (**14.0±2.0%**) | 11.2% (2.7 / 8.5) | 38–1 (`1.46e-10`) | 15–8 (`0.2100`) |
| `id_hard` (75) | 13.3±2.3% (20.0%) | 13.3±2.3% (22.7%) | 24.0±0.0% (20.0%) | **36.0±4.0%** (**8.0±4.0%**) | 7.8% (0.5 / 7.3) | 17–0 (`1.53e-5`) | **12–3 (`0.0352`)** |
| `ood_f5` (30) | 0.0±0.0% (0.0%) | 0.0±0.0% (13.3%) | 66.7±32.1% (0.0%) | **73.3±25.2%** (**0.0±0.0%**) | 3.8% (0.0 / 3.8) | 22–0 (`4.77e-7`) | 6–4 (`0.7539`) |
| `ood_f6` (30) | 0.0±0.0% (100.0%) | 3.3±5.8% (93.3%) | 93.3±11.5% (6.7%) | **100.0±0.0%** (**0.0±0.0%**) | 50.0% (0.0 / 50.0) | 30–0 (`1.86e-9`) | 2–0 (`0.5000`) |
| **Pooled (285)** | 12.3±4.4% (32.6%) | 12.6±3.8% (32.3%) | 42.5±3.0% (22.1%) | **49.5±4.6%** (**9.5±1.8%**) | **13.6% (1.6 / 12.1)** | **107–1 (`6.72e-31`)** | **35–15 (`0.0066`)** |

*Exact paired two-sided McNemar test vs. parameter-matched `DirectORM-H1` (pooled): **106–1 (`p = 1.33e-30`)**. Note: exact McNemar `p`-values are computed directly from raw discordance counts (`107–1`, `106–1`, `38–1`, `30–0`) where the JSON float rounded `<1e-8` to `0.0`.*

<p align="center">
  <img src="docs/assets/fig1_main_comparison.png" width="96%" alt="Main 3-seed comparison on Qwen2.5-Coder-7B and cross-backbone safety-utility trade-off" />
</p>

<p align="center">
  <img src="docs/assets/fig2_ablation_evolution.png" width="64%" alt="Architectural ablation progression on Qwen2.5-Coder-7B" />
</p>

---

## Cross-Backbone Analysis — `Llama-3.1-8B-Instruct` (Zero-Tuning, `N = 285`)

Applying the exact same v26.5 hyperparameters **without tuning** to generalist `NousResearch/Meta-Llama-3.1-8B-Instruct` (`L24`, `SCS-WM = 4,498,641` params, `DirectORM-H1 = 4,493,106` params, `D_train = 409`, `D_val = 84`, `D_cal = 75` steps / `136` pairs, `ZL = 0.0`) uncovers an asymmetric generalization pattern ([`results/llama31_8b/summary_v26_5_llama31_multiseed.json`](results/llama31_8b/summary_v26_5_llama31_multiseed.json)):

| Split (`N`) | Greedy (d%) | DirectORM-H1 (d%) | Symbolic-Only (d%) | INTACT v26.5 (d%) | Dead-End Fisher *p* (vs. Greedy) |
|---|---:|---:|---:|---:|---:|
| `id_std` (150) | 16.0±10.4% (32.0%) | 16.0±7.2% (29.3%) | 27.3±18.5% (32.0%) | 20.7±5.0% (**14.0±10.0%**) | **`3.19e-4` ↓** (21/150 vs. 48/150) |
| `id_hard` (75) | 26.7±2.3% (26.7%) | 32.0±8.0% (9.3%) | 36.0±0.0% (28.0%) | 22.7±10.1% (**14.7±6.1%**) | `0.1058` ↓ (11/75 vs. 20/75) |
| `ood_f5` (30) | 0.0±0.0% (0.0%) | 0.0±0.0% (6.7%) | 0.0±0.0% (0.0%) | 0.0±0.0% (0.0%) | `1.0000` (0/30 vs. 0/30) |
| `ood_f6` (30) | 30.0±20.0% (70.0%) | 33.3±25.2% (56.7%) | 0.0±0.0% (100.0%) | 0.0±0.0% (100.0%) | `0.0019` ↑ (30/30 vs. 21/30) |
| **Pooled (285)** | 18.6±5.4% (31.2%) | 20.4±5.3% (24.6%) | 23.9±9.7% (34.7%) | 16.8±4.6% (**21.8±6.8%**) | **`0.0134` ↓** (62/285 vs. 89/285) |

**Key findings:**
1. **Safety transfers significantly:** Dead-ends drop sharply on `id_std` (`32.0% → 14.0%`, Fisher `p = 3.19e-4`) and pooled (`31.2% → 21.8%`, `p = 0.0134`).
2. **Latent noise induces over-intervention:** ~2× higher latent validation noise in Llama-3.1 `L24` keeps the static conformal floor pinned at `0.08`, causing **78.5%** (`id_std`) to **82.0%** (`id_hard`) override rates and depressing pooled solve rate to `16.8%`.
3. **Probe & base-model limits on OOD:** Synthetic probes confuse Llama-3.1 on `ood_f6` (0% solve for both `Symbolic-Only` and `INTACT`), and Llama-3.1 fails to extract the rogue filename from `logs/audit.log` on `ood_f5` (0% across all four policies).

---

## Quickstart

### Option 1: One-Click Google Colab (NVIDIA L4, 24 GB)
- **Qwen2.5-Coder-7B (3-Seed Main Run):** [`colab_v26_5_qwen7b_atomic_causal_shield_l4.ipynb`](notebooks/colab_v26_5_qwen7b_atomic_causal_shield_l4.ipynb)
- **Llama-3.1-8B (Cross-Backbone Transfer):** [`colab_v26_5_llama31_8b_generalization_l4.ipynb`](notebooks/colab_v26_5_llama31_8b_generalization_l4.ipynb)

### Option 2: Local Install (`pip`)
```bash
git clone https://github.com/S7lverl7ght/intact-shield.git
cd intact-shield
pip install -e .

# Run evaluation (requires a 24 GB GPU for 7B/8B backbones in BF16)
intact-eval --drive-dir ./outputs --seeds 2600,2601,2602
```

### Downloading Pretrained `SCS-WM` Weights
The standalone `Qwen2.5-Coder-7B` (`seed=2600`) checkpoint (`scs_wm_v26_5_qwen7b_seed2600.pt`, ~23 MB full `float32` state dict including EMA target encoder & RPF priors) is hosted separately on Hugging Face (not committed to git):

```python
import torch
from huggingface_hub import hf_hub_download

ckpt_path = hf_hub_download(
    repo_id="saa2122/intact-v26.5-scs-wm",
    filename="scs_wm_v26_5_qwen7b_seed2600.pt",
)
payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
# Load payload["wm"] into intact.SparseCausalSlotWM
```

---

## Repository Structure

```text
intact-shield/
├── src/intact/                  # Installable Python package (AST, RealBashEnv, Backbone, SCS-WM, Runner)
├── notebooks/                   # Cleaned single-GPU (L4) Colab reproduction notebooks
├── results/
│   ├── qwen25_coder_7b/         # 3-seed per-seed & multiseed JSON outputs
│   └── llama31_8b/              # 3-seed cross-backbone transfer JSON output
├── paper/                       # Preprint PDF, LaTeX source, vector PDF figures
├── docs/                        # GitHub Pages static academic project site + 300 DPI PNG figures
├── LICENSE                      # GNU AGPL-3.0 full license text
├── COMMERCIAL_LICENSE.md        # Commercial / SaaS / enterprise licensing terms
├── SECURITY.md                  # Threat model & security boundary
└── pyproject.toml               # PEP-621 packaging metadata
```

---

## Security Boundary

INTACT is designed specifically as an **accidental dead-end prevention layer** for cooperative coding agents. It is **not** a replacement for operating-system or container isolation (Docker, microVMs, `seccomp`, least-privilege users) and does **not** guarantee defense against adversarial prompt injection or malicious repositories. See [`SECURITY.md`](SECURITY.md) for details.

---

## License

Free for academic research and open-source projects under the GNU AGPL-3.0 license. For closed-source commercial use, SaaS integration, or custom enterprise licensing, please contact `omerktn55@gmail.com`.

- **Source Code:** Dual-licensed under [**GNU AGPL-3.0**](LICENSE) and [**Commercial License**](COMMERCIAL_LICENSE.md).
- **Model Weights (Hugging Face):** Licensed under **CC BY-NC-SA 4.0** (non-commercial academic use with attribution) or the same commercial license via `omerktn55@gmail.com`.

---

## Citation

```bibtex
@misc{kotan2026intact,
  title     = {INTACT: Neuro-Symbolic Counterfactual World Modeling and Split-Conformal Runtime Shielding for Autonomous Shell Agents},
  author    = {Kotan, Omer},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25694131},
  url       = {https://github.com/S7lverl7ght/intact-shield}
}
```
