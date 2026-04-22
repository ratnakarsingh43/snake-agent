from env import SnakeEnv

env = SnakeEnv()
obs, info = env.reset()

print(f"Observation space: {env.observation_space}")
print(f"Action space: {env.action_space}")
print(f"Initial observation: {obs}")
print(f"Observation shape: {obs.shape}")

for step in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)

    if reward != 0:
        print(f"Step {step} | Action: {action} | Reward: {reward} | Score: {info['score']}")

    if terminated:
        print(f"Episode ended at step {step}")
        obs, info = env.reset()

import pygame
pygame.quit()