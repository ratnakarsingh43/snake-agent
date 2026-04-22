from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
import gymnasium as gym

env = gym.make("CartPole-v1")

model = PPO("MlpPolicy", env, verbose=1)

print("=== BEFORE TRAINING ===")
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
print(f"Mean reward: {mean_reward} +/- {std_reward}")

print("\n=== TRAINING ===")
model.learn(total_timesteps=100000)

print("\n=== AFTER TRAINING ===")
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
print(f"Mean reward: {mean_reward} +/- {std_reward}")

model.save("cartpole_ppo")

env.close()