from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

for seed in [1, 2, 3]:
    env = make_vec_env("LunarLander-v3", n_envs=8, seed=seed)  # no fuel penalty
    model = PPO("MlpPolicy", env, verbose=1, seed=seed)
    model.learn(total_timesteps=500_000)
    model.save(f"rocket_{seed}")