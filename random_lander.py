import gymnasium as gym

env=gym.make("LunarLander-v3",render_mode="human")
obs,info=env.reset()

for _ in range(500):
    action=env.action_space.sample(); #action_space is the set of allowed moves. sample() picks one at random , 0 nothing ,1 left engine,2 main engine , 3 right engine
    obs,reward,done,trunc,info=env.step(action)
    print(action,round(float(reward),2))

    if done or trunc:
        obs,info=env.reset()

env.close()
