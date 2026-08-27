# Transferable Graph-Based Reinforcement Learning for Constrained Sequencing with Stateful Shared Resources: An Application to Analog and Mixed-Signal Integrated-Circuit Testing
Open-source implementation of a **cross-model generalizable test-ordering** method for **analog/mixed-signal ICs**.

This repository contains the core method from the paper: **heterogeneous graph encoding (GNN) + Pointer Network size-adaptive decoding + sequence-level reinforcement learning (Light-GSPO) + constraint-adaptive composite time reward**, together with the **datasets** used in the formal experiments (production-line raw test cases and simulation-ready YAML). It does **not** include RL algorithm baselines, constraint-handling comparison pipelines, the full Exp1–4 experiment suite, or meta-heuristic baselines.

---



## 1. Overview



### 1.1 Problem

In production-line testing, instrument states can be reused across test items, so the **total test time (makespan)** strongly depends on the **execution order**. Under the small-batch, multi-variety, and customized production paradigm, new models require fast test-program debugging. Existing dynamic programming or meta-heuristic approaches struggle to jointly meet **cross-model generalization** and **real-time interactive response**.

This project formulates analog/mixed-signal IC test ordering as a **constrained combinatorial optimization** problem and uses graph neural networks with sequence-level RL to transfer from a **single training model** to **unseen chip models**.

### 1.2 Method Pipeline

```
Test items / instruments / constraints → heterogeneous graph (GNN)
        ↓
Pointer Network (size-adaptive sequence decoding)
        ↓
Light-GSPO sequence-level policy optimization
  + constraint-adaptive composite time reward
  + curriculum learning / GSC (group-size control)
        ↓
JSP scheduling simulation → makespan + constraint violations → reward
```


| Component                     | Role                                                                                                        |
| ----------------------------- | ----------------------------------------------------------------------------------------------------------- |
| **Heterogeneous graph + GNN** | Encode usage and constraint relations among test items and instruments                                      |
| **Pointer Network**           | Size-adaptive sequence decoding for variable N                                                              |
| **Composite time reward**     | Map constraint violations into physically meaningful equivalent-time penalties without manual weight tuning |
| **Light-GSPO**                | Lightweight sequence-level policy optimization via on-policy updates with within-group relative advantages  |
| **GSC / curriculum**          | Stabilize long-sequence training; learn time first, then introduce constraints                              |


In the paper setting, the policy is trained only on **HCE8055** and evaluated for cross-model generalization on **15** held-out chip models (average relative improvement about **9.90%**).

---



## 2. Dataset



### 2.1 Declaration

This repository releases two complementary forms of the same chip-test corpus for open use:


| Location    | Content                                                                                                                                     | Intended use                                                                                                                                                                                                                                           |
| ----------- | ------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `raw_data/` | Production-line **original, loadable test-case files** (chip XMLs under `raw_data/testcase/`, instrument XMLs under `raw_data/instrument/`) | Reference for native program structure; **readers must implement their own format adaptation / tooling** before loading on a production test system or integrating with other pipelines (this repo does not ship a turnkey loader for arbitrary hosts) |
| `configs/`  | **Converted YAML** for the simulation environment in this repo (per-chip suites + `instruments_config.yaml`)                                | Training, inference, and JSP scheduling simulation with Light-GSPO                                                                                                                                                                                     |


Readers may use either form according to their own needs (reproduction, secondary research, or integration with other pipelines). Using `raw_data/` outside this package **requires self-developed format adaptation**. The training and inference scripts here consume `configs/` **only**; `raw_data/` is the upstream source and is not required at runtime.

### 2.2 Chip split (formal experiments)


| Split             | Chips                                                                                                                                                                   |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Train (1)**     | `HCE8055`                                                                                                                                                               |
| **Held-out (15)** | `HCE22975`, `HCE3003`, `HCE3009`, `HCE4600`, `HCE4613`, `HCE4615`, `HCE4620`, `HCE4622`, `HCE4628`, `HCE4630`, `HCE4644`, `HCE4700`, `HCE60M1404`, `HCE8027`, `HCE8056` |


Simulation instrument library: `configs/instruments_config.yaml`.

### 2.3 Pretrained model (HCE8055)

This package includes a **locally pretrained Light-GSPO checkpoint** trained on **HCE8055** (soft constraint + composite time reward, `gnn` + `pointer`, 200 steps). Paths below are relative to the repository root.

**Weights** (`saved_models/gnn_pointer/`):


| File                                                                        | Role                                       |
| --------------------------------------------------------------------------- | ------------------------------------------ |
| `saved_models/gnn_pointer/light_gspo_latest_cstr-soft_HCE8055.pth`          | Latest pointer (recommended for inference) |
| `saved_models/gnn_pointer/light_gspo_cstr-soft_HCE8055_ep200.pth`           | Episode / step-200 snapshot                |
| `saved_models/gnn_pointer/light_gspo_cstr-soft_HCE8055_20260809_121804.pth` | Timestamped run checkpoint                 |


**Training log** (same run `20260809_121804`):

```
logs/rl-light_gspo_enc-gnn_dec-pointer_arch-gnn_pointer_cstr-soft_src-HCE8055_20260809_121804/
├── events.out.tfevents.*              # TensorBoard
├── training_artifacts_manifest.json   # Artifact index
├── training_curves/                   # Metrics CSV/JSON + plots
├── gsc_control/                       # GSC / CUSUM traces
└── sequence_space/                    # Rollout archive / embeddings
```

Example inference with the released weight:

```bash
python infer.py saved_models/gnn_pointer/light_gspo_latest_cstr-soft_HCE8055.pth \
  --test-config configs/HCE8055.yaml
```

---



## 3. Repository Layout

```
AC_Step_Method/
├── README.md
├── config.py                      # Global configuration
├── unified_rl_train.py            # Light-GSPO training entry
├── infer.py                       # Inference: checkpoint → optimized order
├── requirements.txt
├── environment.yml
├── raw_data/                      # Production-line original loadable test cases (XML)
│   ├── testcase/                  # Per-chip test programs
│   └── instrument/                # Instrument definition XMLs
├── configs/                       # Converted YAML for the simulation environment
├── saved_models/                  # Released / trained policy checkpoints
├── logs/                          # Training logs (TensorBoard, curves, GSC)
├── RL/                            # Light-GSPO / curriculum / GSC / rewards
├── models/                        # GNN encoder + Pointer decoder
├── environment/                   # Test env, graph builder, JSP solver
└── utils/                         # Training session, constraint modes, checkpoints
```

New training runs also write under `logs/` and `saved_models/` by default.

---



## 4. Installation



### Option A: Conda (recommended)

Target stack: **Python 3.12 + PyTorch 2.10.0 + CUDA 12.8**.

```bash
conda env create -f environment.yml
conda activate RL

# 1) CUDA 12.8 PyTorch / PyG (special indexes — not listed in requirements.txt)
pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu128
pip install torch-geometric
pip install pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv \
  -f https://data.pyg.org/whl/torch-2.10.0+cu128.html

# 2) Remaining project deps (numpy, pandas, tensorboard, ...)
pip install -r requirements.txt
```

`environment.yml` only provides Python 3.12. Torch / PyG stay out of `requirements.txt` to avoid a second install from PyPI (which would pull CPU wheels).

### Option B: Manual install

Same target stack; create any Python 3.12 virtualenv, then run the same pip steps as Option A (torch/PyG first, then `pip install -r requirements.txt`).

CPU-only fallback indexes are documented at the top of `requirements.txt`.

---



## 5. How to Run

Run all commands from the repository root.

### 5.1 Train Light-GSPO

Defaults: HCE8055, soft constraints, composite time reward, curriculum on, GSC on.

```bash
python unified_rl_train.py --num_steps 200

# Multi-seed training (default 10 seeds: 123–132)
python unified_rl_train.py --multi-seed --num_steps 200

# Group size / GSC toggles
python unified_rl_train.py --group_size 8 --gsc
python unified_rl_train.py --no-gsc
```

Common options:


| Argument              | Meaning                                               |
| --------------------- | ----------------------------------------------------- |
| `--num_steps`         | Training steps (formal experiments typically use 200) |
| `--group_size`        | Group size G (default 8)                              |
| `--multi-seed`        | Multi-seed training                                   |
| `--seeds 123 124 ...` | Explicit seed list                                    |
| `--gsc` / `--no-gsc`  | Enable / disable GSC                                  |




### 5.2 Inference (Cross-Model Test Ordering)

```bash
# Positional checkpoint path; --test-config selects the target chip YAML
python infer.py path/to/checkpoint.pth --test-config configs/HCE8055.yaml

# Infer on a held-out chip (cross-model)
python infer.py path/to/checkpoint.pth --test-config configs/HCE8056.yaml
```

More options:

```bash
python infer.py -h
python unified_rl_train.py -h
```

---



## 6. Key Configuration (`config.py`)


| Setting                                | Typical formal value                | Description                            |
| -------------------------------------- | ----------------------------------- | -------------------------------------- |
| `RL_ALGORITHM`                         | `light_gspo`                        | Training algorithm (fixed)             |
| `TEST_CONFIG_PATH`                     | `./configs/HCE8055.yaml`            | Training chip                          |
| `INSTRUMENT_CONFIG_PATH`               | `./configs/instruments_config.yaml` | Instrument library                     |
| `POLICY_ENCODER_TYPE`                  | `gnn`                               | Graph encoder                          |
| `DECODER_TYPE`                         | `pointer`                           | Sequence decoder                       |
| `FINE_TUNE_TOTAL_STEPS`                | `200`                               | Training steps                         |
| `PPO_ROLLOUT_SIZE` / `GSPO_GROUP_SIZE` | `8`                                 | Group size G                           |
| `CONSTRAINT_REWARD_MODE`               | `composite_time`                    | Composite time reward                  |
| `RL_CURRICULUM_ENABLED`                | `True`                              | Curriculum learning                    |
| `GSC_ENABLED`                          | `True`                              | GSC (group-size control) master switch |
| `GSC_S_GOAL`                           | `0.15`                              | Stability target S_{\mathrm{goal}}     |
| `GSC_G_MIN` / `GSC_G_MAX`              | `8` / `16`                          | Adaptive group-size bounds             |


---



## 7. Paper

For the detailed method description, experimental setup, and results, please refer to the accompanying paper:

**Title:** Cross-Model Generalizable Test Ordering for Analog/Mixed-Signal ICs via Graph Neural Networks and Sequence-Level Reinforcement Learning

**Keywords:** Analog/mixed-signal IC testing, test ordering, cross-model generalization, graph neural network, pointer network, sequence-level reinforcement learning

This repository provides code and datasets for reproduction. The paper is the authoritative technical reference.