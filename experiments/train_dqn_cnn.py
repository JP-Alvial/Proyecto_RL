from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.utils import set_random_seed

from environments.gym_wrapper import GameOfLifeGymEnv


# Convierte el tablero N x N en una observación de imagen (1, N, N),
# sin redimensionarlo. Se conservan exactamente las células originales.
class GridToImage20(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)

        if len(env.observation_space.shape) != 2:
            raise ValueError(
                "Se esperaba una observación 2D (alto, ancho), "
                f"pero se recibió {env.observation_space.shape}."
            )

        height, width = env.observation_space.shape
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(1, height, width),
            dtype=np.uint8,
        )

    def observation(self, observation):
        # Convertir primero a un tipo que pueda representar 255.
        # El entorno original puede entregar el tablero como int8.
        grid = np.asarray(observation, dtype=np.float32)

        if grid.ndim != 2:
            raise ValueError(
                f"Se esperaba una observación 2D, se recibió {grid.shape}."
            )

        # El Juego de la Vida usa estados binarios: 0 = muerta, 1 = viva.
        # Se convierte a 0/255 para que SB3 trate la entrada como imagen
        # y la normalice internamente a [0, 1].
        grid = np.clip(grid, 0.0, 1.0)
        image_uint8 = (grid * 255.0).astype(np.uint8)

        return np.expand_dims(image_uint8, axis=0)


class GameOfLifeCNN(BaseFeaturesExtractor):
    """
    Extractor convolucional para tableros pequeños (por ejemplo, 20x20).

    Usa convoluciones 3x3 con padding para conservar la información espacial.
    Adaptive pooling permite mantener una dimensión de salida fija.
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 256):
        super().__init__(observation_space, features_dim)

        n_input_channels = observation_space.shape[0]

        self.cnn = nn.Sequential(
            nn.Conv2d(n_input_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 5)),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.as_tensor(observation_space.sample()[None]).float()
            n_flatten = self.cnn(sample).shape[1]

        self.linear = nn.Sequential(
            nn.Linear(n_flatten, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.linear(self.cnn(observations))


def build_env(args, seed: int, monitor_path: Path):
    env = GameOfLifeGymEnv(
        grid_size=args.grid_size,
        density=args.density,
        max_generations=args.max_generations,
    )
    env = GridToImage20(env)
    env = Monitor(env, filename=str(monitor_path))
    env.reset(seed=seed)
    return env


def plot_logs(log_dir: Path, output_dir: Path, window: int):
    try:
        x, y = ts2xy(load_results(str(log_dir / "train")), "episodes")
        if len(y):
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(x, y, alpha=0.3, label="Retorno por episodio")
            if len(y) >= window:
                ma = np.convolve(y, np.ones(window) / window, mode="valid")
                ax.plot(
                    x[window - 1:],
                    ma,
                    linewidth=2,
                    label=f"Media móvil ({window})",
                )
            ax.set(
                title="CNN-DQN (CNN personalizada 20x20): recompensa vs episodio",
                xlabel="Episodio",
                ylabel="Retorno acumulado",
            )
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / "cnn_dqn_reward_vs_episode.png", dpi=120)
            plt.close(fig)
    except (FileNotFoundError, ValueError) as exc:
        print("No se pudo crear la gráfica de entrenamiento:", exc)

    eval_file = log_dir / "evaluations.npz"
    if eval_file.exists():
        data = np.load(eval_file)
        timesteps = data["timesteps"]
        results = data["results"]
        mean = results.mean(axis=1)
        std = results.std(axis=1)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(timesteps, mean, marker="o", label="Retorno medio de evaluación")
        ax.fill_between(timesteps, mean - std, mean + std, alpha=0.2)
        ax.set(
            title="CNN-DQN (CNN personalizada 20x20): evaluación durante entrenamiento",
            xlabel="Timesteps",
            ylabel="Retorno medio",
        )
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "cnn_dqn_evaluation_vs_timesteps.png", dpi=120)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Entrenamiento DQN con CNN personalizada sobre el tablero original."
    )
    parser.add_argument("--total-timesteps", type=int, default=200_000)
    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--density", type=float, default=0.2)
    parser.add_argument("--max-generations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=5_000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--train-freq", type=int, default=4)
    parser.add_argument("--target-update-interval", type=int, default=1_000)
    parser.add_argument("--exploration-fraction", type=float, default=0.2)
    parser.add_argument("--exploration-final-eps", type=float, default=0.05)

    parser.add_argument("--eval-freq", type=int, default=5_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--window", type=int, default=20)
    parser.add_argument("--output", default="results/cnn_dqn")
    parser.add_argument("--tensorboard", action="store_true")
    args = parser.parse_args()

    if args.total_timesteps <= 0 or args.grid_size < 3:
        parser.error("total-timesteps debe ser positivo y grid-size >= 3")
    if not 0.0 <= args.density <= 1.0:
        parser.error("density debe estar entre 0 y 1")
    if args.max_generations <= 0:
        parser.error("max-generations debe ser positivo")
    if args.eval_freq <= 0 or args.eval_episodes <= 0:
        parser.error("eval-freq y eval-episodes deben ser positivos")

    set_random_seed(args.seed)

    output_dir = Path(args.output)
    logs_dir = output_dir / "logs"
    models_dir = output_dir / "models"
    train_dir = logs_dir / "train"
    eval_dir = logs_dir / "eval"

    for directory in (train_dir, eval_dir, models_dir / "best"):
        directory.mkdir(parents=True, exist_ok=True)

    train_env = build_env(args, args.seed, train_dir / "monitor.csv")
    eval_env = build_env(args, args.seed + 10_000, eval_dir / "monitor.csv")

    # EvalCallback guarda el mejor modelo según el retorno medio de evaluación.
    callback = EvalCallback(
        eval_env,
        best_model_save_path=str(models_dir / "best"),
        log_path=str(logs_dir),
        eval_freq=max(args.eval_freq, 1),
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
    )

    # Se conserva CnnPolicy y todos los hiperparámetros originales,
    # pero se reemplaza NatureCNN por un extractor apto para entradas 20x20.
    policy_kwargs = dict(
        features_extractor_class=GameOfLifeCNN,
        features_extractor_kwargs=dict(features_dim=256),
        normalize_images=True,
    )

    model = DQN(
        "CnnPolicy",
        train_env,
        policy_kwargs=policy_kwargs,
        learning_rate=args.learning_rate,
        buffer_size=args.buffer_size,
        learning_starts=args.learning_starts,
        batch_size=args.batch_size,
        gamma=args.gamma,
        train_freq=args.train_freq,
        gradient_steps=1,
        target_update_interval=args.target_update_interval,
        exploration_fraction=args.exploration_fraction,
        exploration_final_eps=args.exploration_final_eps,
        tensorboard_log=str(logs_dir / "tensorboard") if args.tensorboard else None,
        verbose=1,
        seed=args.seed,
        device="auto",
    )

    print(f"Observación original: {train_env.unwrapped.observation_space}")
    print(f"Observación para CNN: {train_env.observation_space}")
    print(f"Acciones: {train_env.action_space.n}")
    print("Extractor: GameOfLifeCNN (entrada sin redimensionar)")
    print(f"Entrenando {args.total_timesteps:,} timesteps en {model.device}")

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=callback,
        log_interval=10,
        progress_bar=True,
        tb_log_name="CNN_DQN_GameOfLife",
    )

    final_model_path = models_dir / "cnn_dqn_final"
    model.save(str(final_model_path))
    plot_logs(logs_dir, output_dir, args.window)

    train_env.close()
    eval_env.close()

    print(f"Modelo final: {final_model_path}.zip")
    print(f"Mejor modelo: {models_dir / 'best' / 'best_model.zip'}")
    print(f"Resultados: {output_dir}")


if __name__ == "__main__":
    main()
