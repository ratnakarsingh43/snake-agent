import torch
import random
import numpy as np
from collections import deque
from model import LinearQNet
import torch.optim as optim
import torch.nn as nn

MAX_MEMORY = 100_000
BATCH_SIZE = 1000
LR = 0.001
GAMMA = 0.9

class Agent:
    def __init__(self):
        self.n_games = 0
        self.epsilon = 0
        self.gamma = GAMMA
        self.memory = deque(maxlen=MAX_MEMORY)

        self.model = LinearQNet(91, 256, 3)
        self.optimizer = optim.Adam(self.model.parameters(), lr=LR)
        self.criterion = nn.MSELoss()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_long_memory(self):
        if len(self.memory) < BATCH_SIZE:
            sample = list(self.memory)
        else:
            sample = random.sample(list(self.memory), BATCH_SIZE)

        states, actions, rewards, next_states, dones = zip(*sample)
        self._train_step(
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )

    def train_short_memory(self, state, action, reward, next_state, done):
        self._train_step(
            np.array([state]),
            np.array([action]),
            np.array([reward]),
            np.array([next_state]),
            np.array([done])
            )
    def get_action(self, state):
        if self.epsilon == 0:
            pass  # pure exploitation mode
        else:
            self.epsilon = max(0.01, 0.5 * (0.995 ** self.n_games))
        action = [0, 0, 0]

        if self.epsilon > 0 and random.random() < self.epsilon:
            move = random.randint(0, 2)
            action[move] = 1
        else:
            state_tensor = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state_tensor)
            move = torch.argmax(prediction).item()
            action[move] = 1

        return action

    def _train_step(self, states, actions, rewards, next_states, dones):
        states = torch.tensor(states, dtype=torch.float)
        next_states = torch.tensor(next_states, dtype=torch.float)
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float)

        pred = self.model(states)
        target = pred.clone()

        for i in range(len(dones)):
            Q_new = rewards[i]
            if not dones[i]:
                Q_new = rewards[i] + self.gamma * torch.max(self.model(next_states[i]))
            target[i][torch.argmax(actions[i]).item()] = Q_new

        self.optimizer.zero_grad()
        loss = self.criterion(pred, target)
        loss.backward()
        self.optimizer.step()