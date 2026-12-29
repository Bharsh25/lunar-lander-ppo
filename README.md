<div align="center">

# 🚀 Teaching an AI to Land on the Moon

**It started by crashing. About 500,000 practice steps later, it was landing.**

![Python](https://img.shields.io/badge/Python-3-blue?logo=python&logoColor=white)
![Algorithm](https://img.shields.io/badge/Algorithm-PPO-orange)
![Environment](https://img.shields.io/badge/Gymnasium-LunarLander--v3-green)

![Lander touching down](landing.gif)

*A successful landing by `fuel_3`, one of the better models.*

</div>

---

## 🧠 How it learns

Nobody tells the lander how to fly. It tries, gets a score and adjusts.

```mermaid
flowchart LR
    A["👀 Observe<br/>8 numbers"] --> B["🤔 Choose<br/>1 of 4 actions"]
    B --> C["🌙 Simulator moves"]
    C --> D["🏆 Reward"]
    D -->|PPO learns from it| A
```

## 🧪 The experiment

> **If the main engine costs more, will the lander use it less, and still land safely?**

| | Baseline 🔵 | Fuel penalty 🟠 |
|---|---|---|
| Reward during training | Standard | Extra -0.3 per main engine step |
| Training seeds | 1, 2, 3 | 1, 2, 3 |
| Steps requested per model | 500,000 | 500,000 |

Both used PPO (`MlpPolicy`, default settings, 8 parallel environments). Each model was then tested on the same 100 starts using the **original** reward.

## 📊 Results

| Average over 3 seeds | Baseline 🔵 | Fuel penalty 🟠 |
|---|---|---|
| ⛽ Main engine steps per episode | 169.6 | **142.0** |
| 🎯 Safe landings (out of 100) | **82.0** | 77.7 |
| 🏆 Average reward | 198.4 | **206.6** |

<details>
<summary><b>See all six models</b></summary>

| Model | Average reward | Safe landings (/100) | Main engine steps |
|---|---|---|---|
| rocket_1 | 206.6 | 85 | 186.3 |
| rocket_2 | 194.2 | 89 | 189.7 |
| rocket_3 | 194.3 | 72 | 132.7 |
| fuel_1 | 187.7 | 72 | 144.2 |
| fuel_2 | 192.2 | 75 | 159.8 |
| fuel_3 | 240.0 | 86 | 121.9 |

</details>

## 💡 What I learned

- ⛽ **Less engine use:** about 16% less on average with the penalty.
- 🎯 **Landings:** slightly lower on average, with no clear difference.
- 🎲 **Luck matters:** identical code gave 72 to 89 safe landings, just by changing the seed.
- ⚠️ **Caution:** three seeds are too few for a firm conclusion.

## ▶️ Try it yourself

```bash
python -m venv rocket_ai
source rocket_ai/Scripts/activate   # Git Bash on Windows
# source rocket_ai/bin/activate     # Mac / Linux

pip install swig
pip install "gymnasium[box2d]" stable-baselines3 imageio imageio-ffmpeg

python compare.py                   # test the six saved models
```

To train from scratch, run `python train.py` and `python train_fuel.py` first.

## 📁 What's inside

| File | What it does |
|---|---|
| `random_lander.py` | Flies with random actions |
| `train.py` | Trains the baseline agents |
| `train_fuel.py` | Trains with the fuel penalty |
| `compare.py` | Tests all six models |
| `watch.py` | Shows a trained agent flying |
| `record.py` | Records a landing |

## 🔭 Next missions

- [ ] 🌬️ Fly in wind
- [ ] 🎲 Train with more seeds
- [ ] ⚔️ Compare PPO with DQN
