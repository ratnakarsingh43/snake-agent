from env import SnakeEnv
from agent import Agent
import matplotlib.pyplot as plt
from IPython import display
import numpy as np

plt.ion()

def plot(scores, mean_scores):
    display.clear_output(wait=True)
    display.display(plt.gcf())
    plt.clf()
    plt.title('Training...')
    plt.xlabel('Number of Games')
    plt.ylabel('Score')
    plt.plot(scores, label='Score')
    plt.plot(mean_scores, label='Mean Score')
    plt.legend()
    plt.ylim(ymin=0)
    plt.pause(0.1)

def train():
    scores = []
    mean_scores = []
    total_score = 0
    record = 0

    agent = Agent()
    env = SnakeEnv()

    obs, _ = env.reset()

    while True:
        action = agent.get_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        agent.train_short_memory(obs, action, reward, next_obs, terminated)
        agent.remember(obs, action, reward, next_obs, terminated)

        obs = next_obs

        if terminated:
            env.game.reset()
            obs, _ = env.reset()
            agent.n_games += 1
            agent.train_long_memory()

            score = info['score']
            total_score += score
            mean_score = total_score / agent.n_games

            if score > record:
                record = score
                agent.model.save('model.pth')

            scores.append(score)
            mean_scores.append(mean_score)
            plot(scores, mean_scores)

            print(f"Game: {agent.n_games} | Score: {score} | Record: {record} | Mean: {mean_score:.2f}")

if __name__ == '__main__':
    train()