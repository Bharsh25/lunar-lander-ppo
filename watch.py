import gymnasium as gym
from stable_baselines3 import PPO

env = gym.make("LunarLander-v3", render_mode="human")
model = PPO.load("ppo_lunarlander")  # load the trained agent

for episode in range(10):
    obs,info=env.reset()
    total=0
    done=trunc=False
    while not(done or trunc):
        action, _ = model.predict(obs,deterministic=True)  # use the trained agent to predict the next action
        obs, reward, done, trunc, info = env.step(action)
        total += reward
    print(f"Episode {episode + 1}: Total Reward = {total}")

env.close()