<div align="center">

# Lunar Lander PPO

### Does a higher fuel cost make a reinforcement learning agent fly more efficiently?

![Python](https://img.shields.io/badge/Python-3-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-EE4C2C?style=for-the-badge)
![Gymnasium](https://img.shields.io/badge/Gymnasium-LunarLander--v3-0A7E3B?style=for-the-badge)

<img src="landing.gif" alt="Trained agent landing between the flags" width="600">

[Overview](#overview) · [Results](#results) · [Method](#method) · [Quick start](#quick-start)

</div>

---

## Overview

A PPO agent learns to land a spacecraft by trial and error. I then added an extra cost for firing the main engine and compared both versions across three training seeds each.

| Main engine use | Safe landings | Models trained for the comparison |
|:---:|:---:|:---:|
| **16% lower** with the penalty | **77.7%** vs 82.0% baseline | **6** (3 seeds × 2 versions) |

> **Takeaway:** the penalized agents used less main engine on average, but results varied widely between seeds, so this is a promising signal rather than a proven effect.

## Results

Main engine steps per episode (lower means less fuel used):

```mermaid
xychart-beta
    x-axis [rocket_1, rocket_2, rocket_3, fuel_1, fuel_2, fuel_3]
    y-axis "Main engine steps" 0 --> 200
    bar [186.3, 189.7, 132.7, 144.2, 159.8, 121.9]
```

`rocket_*` models are the baseline and `fuel_*` models were trained with the penalty.

| Average over 3 seeds | Baseline | Fuel penalty |
|---|:---:|:---:|
| Main engine steps | 169.6 | **142.0** |
| Safe landings (out of 100) | **82.0** | 77.7 |
| Reward (original rules) | 198.4 | **206.6** |

<details>
<summary><b>Per-model results</b></summary>
<br>

| Model | Reward | Safe landings (/100) | Main engine steps |
|---|:---:|:---:|:---:|
| rocket_1 | 206.6 | 85 | 186.3 |
| rocket_2 | 194.2 | 89 | 189.7 |
| rocket_3 | 194.3 | 72 | 132.7 |
| fuel_1 | 187.7 | 72 | 144.2 |
| fuel_2 | 192.2 | 75 | 159.8 |
| fuel_3 | 240.0 | 86 | 121.9 |

</details>

## Method

```mermaid
flowchart LR
    A[Observation<br>8 values] --> B[PPO policy]
    B --> C[Action<br>4 choices]
    C --> D[LunarLander-v3]
    D --> A
    D -. reward .-> B
```

- **Algorithm:** PPO with `MlpPolicy` and default hyperparameters, 8 parallel environments.
- **Training:** 500,000 steps requested per model, seeds 1, 2 and 3.
- **Fuel penalty:** an extra -0.3 for every step the main engine fires.
- **Evaluation:** 100 episodes per model with the same starting seeds, scored with the original reward.

## Quick start

```bash
git clone https://github.com/YOUR_USERNAME/lunar-lander-ppo.git
cd lunar-lander-ppo

python -m venv rocket_ai
source rocket_ai/Scripts/activate   # Git Bash on Windows
# source rocket_ai/bin/activate     # Mac / Linux

pip install swig
pip install -r requirements.txt

python compare.py                   # evaluate the six saved models
```

To retrain from scratch, run `python train.py` and `python train_fuel.py`.

## Project structure

| File | Purpose |
|---|---|
| `train.py` | Train the baseline agents |
| `train_fuel.py` | Train with the fuel penalty |
| `compare.py` | Evaluate all six models |
| `record.py` | Record a successful landing |
| `watch.py` | Watch a trained agent |
| `random_lander.py` | Explore the environment with random actions |

## Roadmap

- [ ] Evaluate robustness with wind enabled
- [ ] Train with more seeds
- [ ] Compare PPO with DQN
