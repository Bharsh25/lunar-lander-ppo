import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("LunarLander-v3")

for name in ["rocket_1", "rocket_2", "rocket_3", "fuel_1", "fuel_2", "fuel_3"]:
    model = PPO.load(name)
    score = landed = fuel = 0
    for episode in range(100):
        obs, info = env.reset(seed=episode)  # same 100 starts for both
        done = trunc = False
        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, trunc, info = env.step(int(action))
            score += reward
            fuel += int(action == 2)
        landed += int(done and reward == 100)  # +100 means safe landing
    print(name, "| reward:", round(float(score) / 100, 1),
        "| landed:", landed, "/ 100",
        "| main engine steps:", fuel / 100)