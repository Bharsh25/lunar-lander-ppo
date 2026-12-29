import gymnasium as gym
import imageio.v2 as imageio
from stable_baselines3 import PPO

env = gym.make("LunarLander-v3", render_mode="rgb_array")  # returns pictures
model = PPO.load("fuel_3")

for seed in range(100):  # try starts until one lands safely
    obs, info = env.reset(seed=seed)
    frames = [env.render()]
    done = trunc = False
    while not (done or trunc):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, trunc, info = env.step(int(action))
        frames.append(env.render())
    if done and reward == 100:
        break
else:
    raise SystemExit("No safe landing found")

imageio.imwrite("landing.png", frames[-1])
frames += [frames[-1]] * 50  # hold the ending for a second
imageio.mimsave("landing.mp4", frames, fps=50)
imageio.mimsave("landing.gif", frames[::2], duration=40, loop=0)
print("Saved landing.png, landing.mp4, landing.gif")