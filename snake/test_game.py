from snake_game import SnakeGame
import numpy as np

game = SnakeGame()

while True:
    # random agent just to see the game running
    action = np.array([1, 0, 0])  # always go straight
    reward, game_over, score = game.play_step(action)

    if game_over:
        print(f"Game over! Score: {score}")
        game.reset()