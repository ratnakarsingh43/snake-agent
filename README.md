# 🐍 Snake DQN

A Deep Q-Network agent trained from scratch to play Snake. Built as a foundation for exploring reinforcement learning before scaling to more complex environments.

## Results

|Metric      |Value|
|------------|-----|
|Mean Score  |~15  |
|Record Score|58   |

## Architecture

- **Algorithm:** Deep Q-Network (DQN)
- **State representation:** Grid-based, local danger detection, food direction
- **Replay memory:** Experience replay buffer
- **Training:** Epsilon-greedy exploration with decay

## Project Structure

```
snake-dqn/
├── agent.py         # DQN agent (epsilon-greedy, replay memory, training loop)
├── model.py         # Neural network + QTrainer
├── game.py          # Snake environment (Pygame)
├── helper.py        # Live score plotting
└── model/
    └── model.pth    # Saved model weights
```

## Getting Started

```bash
# Install dependencies
pip install torch pygame matplotlib numpy

# Train from scratch
python agent.py
```

Training plots mean and individual scores live via matplotlib.

## Key Concepts Implemented

- **Bellman equation** for Q-value updates
- **Experience replay** to break correlation between samples
- **Target vs online network** stabilization
- **State encoding** — 11-dimensional boolean vector (danger straight/right/left, direction, food position)

## Next Steps

Moving on to Super Mario Bros with a more capable architecture (likely PPO or A3C via `gym-super-mario-bros`).

## Dependencies

- Python 3.x
- PyTorch
- Pygame
- Matplotlib
- NumPy