<h1 align="center">ARC-AGI-3-RL</h1>

<h3 align="center">
Adapting LLM Agents to Interactive Reasoning through Parallel Exploration
</h3>

<p align="center">
  <a href="https://yunfeixie233.github.io/ARC-AGI-3-RL/paper.pdf">
    <img src="https://img.shields.io/badge/Paper-PDF-red?style=flat-square&logo=arxiv" alt="Paper PDF">
  </a>
  &nbsp;
  <a href="https://yunfeixie233.github.io/ARC-AGI-3-RL/">
    <img src="https://img.shields.io/badge/Project-Website-blue?style=flat-square&logo=googlechrome" alt="Project Website">
  </a>
  &nbsp;
  <a href="https://three.arcprize.org/">
    <img src="https://img.shields.io/badge/ARC--AGI--3-Official_Website-orange?style=flat-square" alt="ARC-AGI-3 Official">
  </a>
  &nbsp;
  <a href="https://github.com/langfengQ/verl-agent">
    <img src="https://img.shields.io/badge/Built_on-verl--agent-181717?style=flat-square&logo=github" alt="Built on verl-agent">
  </a>
</p>

<p align="center">
  <b>Yunfei Xie</b><sup>1</sup> &nbsp;&nbsp;
  <b>Shiyi Lan</b><sup>2</sup> &nbsp;&nbsp;
  <b>Chen Wei</b><sup>1</sup>
  <br>
  <sup>1</sup>Rice University &nbsp;&nbsp; <sup>2</sup>NVIDIA
</p>

---

## Overview

[ARC-AGI-3](https://three.arcprize.org/) is an interactive reasoning benchmark that measures an AI agent's ability to learn new skills through gameplay. No instructions or goals are provided, and game mechanics lie entirely outside pretrained knowledge. This project applies **multi-turn reinforcement learning** to train LLM agents that can autonomously explore and master ARC-AGI-3 game environments.

We introduce two complementary techniques:
- **Online Multi-Turn RLVR with Trajectory Chunking** to adapt the model online by fine-tuning on level-completing trajectories
- **Level-Synchronized Parallel Sampling** to overcome extremely sparse rewards by running many agents in parallel and sharing progress whenever any agent completes a level, substantially increasing level completion rates

Built on the [verl-agent](https://github.com/langfengQ/verl-agent) and [veRL](https://github.com/volcengine/verl) frameworks for scalable multi-turn RL training of LLM agents.

## Table of Contents

- [Overview](#overview)
- [Methodology](#methodology)
  - [Challenges](#challenges)
  - [Our Approach](#our-approach)
- [Results](#results)
  - [Transfer to ALFWorld](#transfer-to-alfworld)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [Data Preparation](#data-preparation)
  - [Training](#training)
  - [Key Training Parameters](#key-training-parameters)
  - [Monitoring](#monitoring)
- [Project Structure](#project-structure)
- [Citation](#citation)
- [Acknowledgments](#acknowledgments)

---

## Methodology

### Challenges

[ARC-AGI-3](https://three.arcprize.org/) presents two fundamental difficulties for RL-based agents:

1. **Fundamentally Novel Mechanics**: Each game features unique, distinct mechanics. No instructions or goals are provided, so agents must discover rules purely through exploration. Models cannot rely on memorized patterns since the mechanics lie outside pretrained knowledge.

2. **Extremely Sparse Learning Signals**: The only feedback is level completion itself. Most action sequences fail to complete any level, and successful trajectories are exceedingly rare (levels typically require 10+ sequential correct actions).

### Our Approach

#### 1. Level-Synchronized Parallel Sampling

Completing a level requires many sequential correct actions, so any single agent rarely succeeds. Deploying multiple independent agents increases the probability that at least one succeeds, drawing on the pass@k principle that multiple independent attempts yield higher success rates. We deploy **k=128 parallel agent instances** simultaneously in independent environments. Each agent independently attempts to complete the current level through its own sequence of actions. When **any agent** completes the current level, **all other agents synchronize to that agent's state** and advance together to the next level, where all k agents resume independent exploration.

#### 2. Online Multi-Turn RLVR with Trajectory Chunking

We apply **Reinforcement Learning with Verifiable Rewards (RLVR)** to improve action selection. Training is conducted in an online setting, where the model interleaves policy updates with environment interaction for each game.

- **Trajectory Chunking**: Divides trajectories into segments of at most **C=5 actions**. Each segment receives a binary reward (`+1.0` if a level is completed, `0.0` otherwise). This bounds trajectory length and improves credit assignment.
- Uses **GRPO with KL-regularized updates** to prevent catastrophic forgetting.

**Overall Pipeline**: The two components form an iterative loop between exploration and learning. Multiple agents explore the environment in parallel, and whenever any agent completes a level, that progress is shared with all others. The successful trajectories are then used to update the policy, which produces a stronger set of agents for the next round of exploration.

---

## Results

Our method achieves near-optimal performance on multiple [ARC-AGI-3](https://three.arcprize.org/) games. Cumulative actions per level (lower is better, `>150` = level not completed):

| Game | Method | L1 | L2 | L3 | L4 | L5 |
|------|--------|:--:|:--:|:--:|:--:|:---:|
| **vc33** | Optimal | 2 | 4 | 8 | 15 | 22 |
| | Base + Parallel | 1 | 2 | 5 | 70 | 79 |
| | **Ours** | **0** | **1** | **4** | **15** | **19** |
| **ft09** | Optimal | 4 | 7 | 13 | 23 | 33 |
| | Base + Parallel | 7 | 9 | >150 | >150 | >150 |
| | **Ours** | **3** | **7** | **78** | >150 | >150 |
| **lp85** | Optimal | 5 | 13 | 29 | >29 | >29 |
| | Base + Parallel | 1 | 66 | >150 | >150 | >150 |
| | **Ours** | **1** | **29** | >150 | >150 | >150 |
| **as66** | Optimal | 3 | 6 | 14 | 20 | >150 |
| | Base + Parallel | 1 | 4 | 6 | 17 | >150 |
| | **Ours** | **1** | **2** | **4** | **6** | >150 |

**Key findings:**
- On **vc33**, our method achieves **19 cumulative actions** vs. the optimal 22, reaching near-human efficiency with only a 7B parameter model.
- **Both components contribute meaningfully**: Parallel sampling enables reaching otherwise-unreachable levels; RLVR requires approximately 4x fewer actions.
- **RLVR unlocks new levels**: On ft09, RLVR enables Level 3 completion (at 78 actions) where parallel sampling alone fails.

### Transfer to ALFWorld

Models trained on ARC-AGI-3 games show substantial improvements on text-based ALFWorld household tasks, demonstrating that skills learned are transferable:

| Source Game | Overall Success Rate |
|-------------|:-------------------:|
| Baseline (no ARC training) | 14.8% |
| ft09-trained | **28.5%** |
| as66-trained | 27.7% |
| vc33-trained | 26.6% |
| lp85-trained | 22.7% |

---

## Installation

### Prerequisites

- Python 3.12
- 8 x A100 GPUs (80GB)
- Conda package manager

### Step 1: Create Environment and Install Dependencies

```bash
conda create -n verl-agent python==3.12 -y
conda activate verl-agent

pip3 install vllm==0.11.0
pip3 install flash-attn --no-build-isolation --no-cache-dir
pip install -e .

pip3 install gymnasium==0.29.1
pip3 install stable-baselines3==2.6.0
pip install alfworld
pip install matplotlib
pip install gym==0.26.2
pip install gym_sokoban==0.0.6
pip install -r requirement_arc.txt
```

Or simply run the install script:

```bash
bash install_arc.sh
```

### Step 2: Install ARC-AGI Toolkit

The [ARC-AGI Toolkit](https://github.com/arcprize/arc-agi) is required for local game execution:

```bash
pip install arc-agi
```

### Step 3: Download Base Model

Download the base model checkpoint (e.g., Qwen2.5-7B-Instruct) to `./checkpoint/`:

```bash
mkdir -p checkpoint
# Download Qwen2.5-7B-Instruct to ./checkpoint/Qwen2.5-7B-Instruct
```

---

## Configuration

### Environment Variables (`.env`)

Create a `.env` file in the project root with the following variables:

```bash
# ARC-AGI API Key (get one at https://three.arcprize.org)
ARC_API_KEY=your_arc_api_key_here

# Weights & Biases (for experiment tracking)
WANDB_API_KEY=your_wandb_api_key_here
WANDB_ENTITY=your_wandb_entity_here

# Cache directories (adjust to your storage)
WANDB_CACHE_DIR=/path/to/cache/
WANDB_CONFIG_DIR=/path/to/cache/
WANDB_DATA_DIR=/path/to/cache/
WANDB_ARTIFACT_DIR=/path/to/cache/
VLLM_CACHE_ROOT=/path/to/cache/
```

**Required keys:**
| Variable | Description | How to obtain |
|----------|-------------|---------------|
| `ARC_API_KEY` | API key for [ARC-AGI-3](https://three.arcprize.org/) environments | Register at [three.arcprize.org](https://three.arcprize.org) and create a key in your user profile |
| `WANDB_API_KEY` | Weights & Biases API key for logging | Sign up at [wandb.ai](https://wandb.ai) |
| `WANDB_ENTITY` | Your W&B team/username | Your W&B account settings |

---

## Usage

### Data Preparation

Before training, prepare the dataset:

```bash
python3 -m examples.data_preprocess.prepare \
    --mode 'visual' \
    --train_data_size 128
```

### Training

Training is launched via shell scripts in `examples/vc33/`. We provide scripts for multiple RL algorithms:

| Script | Algorithm |
|--------|-----------|
| `run_vc33_gigpo.sh` | [GiGPO](https://arxiv.org/abs/2505.10978) (Group-in-Group Policy Optimization) |
| `run_vc33_grpo.sh` | [GRPO](https://arxiv.org/abs/2402.03300) (Group Relative Policy Optimization) |
| `run_vc33_ppo.sh` | [PPO](https://arxiv.org/abs/1707.06347) (Proximal Policy Optimization) |
| `run_vc33_reinforce_pp.sh` | [REINFORCE++](https://arxiv.org/abs/2402.14740) |

**Run training (e.g., GiGPO on vc33):**

```bash
bash examples/vc33/run_vc33_gigpo.sh
```

### Key Training Parameters

The training scripts accept various configuration options. Here are the most important ones for ARC-AGI-3:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `env.env_name` | `arc-agi-3` | Environment identifier |
| `env.game_id` | `vc33-9851e02b` | Specific ARC-AGI-3 game to train on |
| `env.max_steps` | `5` | Maximum actions per trajectory chunk (C=5) |
| `env.arc_text_only` | `true` | Use text-only mode (grid representation) |
| `env.arc_prompt_template` | `ARC_AGI_BASIC_TEMPLATE` | Prompt template for the agent |
| `env.enable_persistence` | `true` | Maintain environment state across training steps |
| `env.enable_sync` | `true` | Enable level-synchronized parallel sampling |
| `env.sync_score_gap` | `1` | Score gap threshold to trigger synchronization |
| `env.sync_strategy` | `random` | Sync policy: `random`, `best_only`, or `round_robin` |
| `env.history_length` | `5` | Number of past steps included in context |
| `env.history_format` | `v1` | History format: `v0` (full), `v1` (compact), `v2` (minimal) |
| `env.history_type` | `valid` | Include only effective actions (`valid`) or all (`all`) |
| `env.use_local` | `true` | Use local ARC engine (recommended for training) |
| `env.enable_no_passing_penalty` | `true` | Apply penalty when score doesn't increase |
| `env.no_passing_penalty_value` | `-0.1` | Penalty value for no progress |
| `data.train_batch_size` | `128` | Number of parallel agent instances (k=128) |
| `algorithm.adv_estimator` | `gigpo` | RL algorithm (GiGPO) |
| `algorithm.gamma` | `0.95` | Discount factor |
| `trainer.total_epochs` | `500` | Total training epochs |
| `trainer.n_gpus_per_node` | `8` | Number of GPUs per node |

### Monitoring

Training logs are tracked via [Weights & Biases](https://wandb.ai). The logger is configured by default:

```yaml
trainer.logger: ['console', 'wandb']
trainer.project_name: 'verl_agent_arcagi'
```

Rollout logs and validation logs are saved to `./rollout_logs/` and `./validation_logs/` respectively.

---

## Project Structure

```
verl_agent/
├── agent_system/
│   ├── environments/
│   │   ├── env_package/arcagi/     # ARC-AGI-3 gym environment (envs.py)
│   │   ├── arc_env_manager.py      # Multi-turn orchestration, memory, sync
│   │   ├── synchronizer.py         # Level-synchronized parallel sampling
│   │   └── prompts/arc_agi.py      # Prompt templates
│   ├── memory/memory.py            # History storage & retrieval
│   ├── multi_turn_rollout/         # Trajectory collection for multi-turn RL
│   └── utils/frameprocessor.py     # Grid component detection
├── examples/
│   ├── data_preprocess/            # Dataset preparation
│   └── vc33/                       # ARC-AGI-3 training scripts (GiGPO, GRPO, PPO, REINFORCE++)
├── verl/                           # Core veRL training framework
├── install_arc.sh                  # Installation script
├── requirement_arc.txt             # ARC-specific Python dependencies
└── .env                            # Environment variables (create this)
```

---

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{xie2026adapting,
  title={Adapting LLM Agents to Interactive Reasoning through Parallel Exploration},
  author={Xie, Yunfei and Lan, Shiyi and Wei, Chen},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2026}
}
```

## Acknowledgments

We would like to thank [Greg Kamradt](https://gregkamradt.com/) and the [ARC Prize Foundation](https://arcprize.org/) for their help. We also thank [Lambda Inc.](https://lambda.ai/) for providing a research grant that supported the computational resources used in this work.

This codebase is built upon:
- [**verl-agent**](https://github.com/langfengQ/verl-agent), a multi-turn RL training framework for LLM agents (GiGPO)
- [**veRL**](https://github.com/volcengine/verl), a scalable reinforcement learning infrastructure for LLMs

We extend our gratitude to the authors and contributors of these projects for their foundational work.
