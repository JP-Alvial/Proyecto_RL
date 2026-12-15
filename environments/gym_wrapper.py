import gymnasium as gym
import numpy as np
from gymnasium import spaces

from environments.environment import GameOfLifeEnv


class GameOfLifeGymEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(self, grid_size=5, density=0.2, seed=None,
                 max_generations=400, render_mode=None):
        super().__init__()
        self.grid_size = grid_size
        self.density = density
        self.max_generations = max_generations
        self.render_mode = render_mode

        self.env = GameOfLifeEnv(seed=seed, grid_size=grid_size,
                                 density=density, max_generations=max_generations)

        # acciones: grid_size^2 celdas + 1 acción "no-op" (la última)
        self.action_space = spaces.Discrete(grid_size ** 2 + 1)
        self.no_op_action = grid_size ** 2
        # observación: matriz binaria grid_size x grid_size
        self.observation_space = spaces.Box(low=0, high=1,
                                            shape=(grid_size, grid_size),
                                            dtype=np.int8)
        self._fig = None

    def _info(self):
        alive = int(self.env.state.sum())
        return {"generation": int(self.env.generation),
                "alive_cells": alive,
                "density": alive / self.grid_size ** 2}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # GameOfLifeEnv.reset usa RandomState(self.seed):
        # misma semilla -> mismo tablero inicial; None -> tablero aleatorio nuevo.
        self.env.seed = seed
        obs = self.env.reset()
        return np.asarray(obs, dtype=np.int8).copy(), self._info()

    def step(self, action):
        action = int(action)
        if action == self.no_op_action:
            action = None
        obs, reward, _ = self.env.step(action)
        obs = np.asarray(obs, dtype=np.int8).copy()

        terminated = bool(obs.sum() == 0)                              # extinción
        truncated = bool(not terminated and
                         self.env.generation >= self.max_generations)  # límite de tiempo

        if self.render_mode == "human":
            self.render()
        return obs, float(reward), terminated, truncated, self._info()

    def render(self):
        if self.render_mode != "human":
            return None
        import matplotlib.pyplot as plt
        if self._fig is None:
            plt.ion()
            self._fig, self._ax = plt.subplots(figsize=(4, 4))
            self._ax.set_xticks([]); self._ax.set_yticks([])
            self._im = self._ax.imshow(self.env.state, vmin=0, vmax=1, cmap="gray")
        self._im.set_data(self.env.state)
        self._ax.set_title(f"generación {self.env.generation} | "
                           f"vivas: {int(self.env.state.sum())}")
        self._fig.canvas.draw_idle()
        plt.pause(0.05)
        return None

    def close(self):
        if self._fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self._fig)
            self._fig = None