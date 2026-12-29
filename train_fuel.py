import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

class FuelPenalty(gym.Wrapper):  # changes the environment's reward
    def step(self, action):
        obs, reward, done, trunc, info = self.env.step(action)
        if action == 2:          # main engine
            reward -= 0.3        # extra fuel cost
        return obs, reward, done, trunc, info

for seed in [1, 2, 3]:
    env = make_vec_env("LunarLander-v3", n_envs=8, seed=seed, wrapper_class=FuelPenalty)
    model = PPO("MlpPolicy", env, verbose=1, seed=seed)
    model.learn(total_timesteps=500_000)
    model.save(f"fuel_{seed}")