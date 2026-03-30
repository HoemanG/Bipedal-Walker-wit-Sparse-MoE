import gymnasium as gym
import time
render_mode = "human"
env = gym.make("BipedalWalker-v3", hardcore=True, render_mode=render_mode)

observation, info = env.reset() # This will open the Pygame window
action = env.action_space.sample()
observation, reward, terminated, truncated, info = env.step(action)
while not terminated or truncated:
    action = env.action_space.sample() # Replace with your agent's policy
    observation, reward, terminated, truncated, info = env.step(action)
    time.sleep(0.01)
    
    if terminated or truncated:
        observation, info = env.reset() # Resets the environment and renders the new start state

env.close() # Closes the rendering window properly