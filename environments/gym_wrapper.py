import gymnasium as gym  
from gymnasium import spaces  
import numpy as np  
import import_ipynb  
from environments.environment import GameOfLifeEnv 
  
class GameOfLifeGymEnv(gym.Env):  
    metadata = {"render_modes": ["human"]}  
  
    def __init__(self, grid_size=5, density=0.2, seed=None, max_generations=400):  
        super().__init__()  
        self.env = GameOfLifeEnv(seed=seed, grid_size=grid_size,  
                                 density=density, max_generations=max_generations)  
        self.grid_size = grid_size  
  
        # acciones: grid_size^2 celdas + 1 acción "no-op" (equivale a step(None))  
        self.action_space = spaces.Discrete(grid_size ** 2 + 1)  
        # observación: matriz binaria grid_size x grid_size  
        self.observation_space = spaces.Box(low=0, high=1,  
                                            shape=(grid_size, grid_size),  
                                            dtype=np.int8)  
  
    def reset(self, rng=None):
        if rng is None:
            rng = np.random.default_rng(self.seed)

        self.generation = 0
        self.state = (
            rng.random((self.grid_size, self.grid_size)) < self.density
        ).astype(np.int8)

        if self.save_states:
            self.states = [self.state.copy()]

        return self.state
  
    def step(self, action):  
        if action == self.grid_size ** 2:       # última acción = no-op  
            action = None  
        obs, reward, done = self.env.step(action)  
        terminated = done                        # densidad 0 o max_generations  
        truncated = False                        # o separa: truncated = self.env.generation > self.env.max_generations  
        return obs.astype(np.int8), reward, terminated, truncated, {}  
  
    def render(self):  
        return self.env.render()                 # requiere save_states=True
