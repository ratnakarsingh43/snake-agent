import torch
import pygame
import numpy as np
from env import SnakeEnv
from agent import Agent

agent = Agent()
agent.model.load('model.pth')
agent.model.eval()
agent.epsilon = 0  # no exploration, pure exploitation

env = SnakeEnv()
obs, _ = env.reset()

while True:
    action = agent.get_action(obs)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated:
        print(f"Game over! Score: {info['score']}")
        obs, _ = env.reset()