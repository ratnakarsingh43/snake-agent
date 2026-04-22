import gymnasium as gym
from gymnasium import spaces
import numpy as np
from snake_game import SnakeGame, Direction, Point

class SnakeEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.game = SnakeGame()

        # 3 possible actions: straight, right, left
        self.action_space = spaces.Discrete(3)

        # Observation space: Snake body upto 20 segments, head, and food positions on a 32x24 grid
        self.observation_space = spaces.Box(
            low=-1, high=1, shape=(91,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        self.game.reset()
        return self._get_observation(), {}
    
    def step(self, action):
        action_array = [0, 0, 0]
        action_array[int(np.argmax(action))] = 1

        reward, game_over, score = self.game.play_step(action_array)

        observation = self._get_observation()
        terminated = game_over
        truncated = False
        info = {"score": score}

        return observation, reward, terminated, truncated, info

    def render(self):
        pass  # pygame renders automatically in play_step

    def _get_observation(self):
        game = self.game
        head = game.head
        dir = game.direction
        
        point_l = Point(head.x - 20, head.y)
        point_r = Point(head.x + 20, head.y)
        point_u = Point(head.x, head.y - 20)
        point_d = Point(head.x, head.y + 20)
        
        dir_l = float(dir == Direction.LEFT)
        dir_r = float(dir == Direction.RIGHT)
        dir_u = float(dir == Direction.UP)
        dir_d = float(dir == Direction.DOWN)

        food_l = float(game.food.x < head.x)
        food_r = float(game.food.x > head.x)
        food_u = float(game.food.y < head.y)
        food_d = float(game.food.y > head.y)

        MAX_SEGMENTS = 40
        body_obs = []
        for pt in game.snake[1:MAX_SEGMENTS + 1]:
            dx = (pt.x - head.x) / game.w
            dy = (pt.y - head.y) / game.h
            body_obs.append(dx)
            body_obs.append(dy)

        while len(body_obs) < MAX_SEGMENTS * 2:
            body_obs.append(0.0)
            
        danger_straight = float(
            (dir_r and game.is_collision(point_r)) or
            (dir_l and game.is_collision(point_l)) or
            (dir_u and game.is_collision(point_u)) or
            (dir_d and game.is_collision(point_d)))

        danger_right = float(
            (dir_u and game.is_collision(point_r)) or
            (dir_d and game.is_collision(point_l)) or
            (dir_l and game.is_collision(point_u)) or
            (dir_r and game.is_collision(point_d)))

        danger_left = float(
            (dir_d and game.is_collision(point_r)) or
            (dir_u and game.is_collision(point_l)) or
            (dir_r and game.is_collision(point_u)) or
            (dir_l and game.is_collision(point_d)))

        obs = [danger_straight, danger_right, danger_left,
            dir_l, dir_r, dir_u, dir_d,
            food_l, food_r, food_u, food_d] + body_obs
        
        return np.array(obs, dtype=np.float32)