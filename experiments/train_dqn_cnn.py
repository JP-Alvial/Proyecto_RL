from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import set_random_seed

from environments.gym_wrapper import GameOfLifeGymEnv


class OneConvExtractor(BaseFeaturesExtractor):
    """
    Extractor para observaciones 2D del Juego de la Vida.

    Arquitectura:
        tablero (N x N)
        -> 1 capa convolucional (1 canal -> 16 filtros, kernel 3x3)
        -> ReLU
        -> MaxPool 2x2
        -> Adaptive Average Pool 5x5
        -> Flatten (400 características)

    Después, DQN aplica las dos capas densas ocultas definidas en net_arch.
    """

    def __init__(self, observation_space, features_dim: int = 400):
        if len(observation_space.shape) != 2:
            raise ValueError(
                "Se esperaba una observación 2D (alto, ancho), "
                f"pero se recibió {observation_space.shape}."
            )

        super().__init__(observation_space, features_dim)

        self.cnn = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=16,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((5, 5)),
            nn.Flatten(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # SB3 entrega (batch, alto, ancho). Conv2d espera (batch, canales, alto, ancho).
        x = observations.unsqueeze(1).float()
        return self.cnn(x)


def build_env(args, seed: int, monitor_path: Path):
    env = GameOfLifeGymEnv(
        grid_size=args.grid_size,
        density=args.density,
        max_generations=args.max_generations,
    )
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
                title="CNN-DQN: recompensa vs episodio",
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
            title="CNN-DQN: evaluación durante entrenamiento",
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
        description="Entrenamiento DQN con una capa convolucional y dos capas densas ocultas."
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

    # Una convolución + dos capas densas ocultas de 256 neuronas cada una.
    policy_kwargs = {
        "features_extractor_class": OneConvExtractor,
        "features_extractor_kwargs": {"features_dim": 400},
        "net_arch": [256, 256],
    }

    model = DQN(
        "MlpPolicy",
        train_env,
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
        policy_kwargs=policy_kwargs,
        tensorboard_log=str(logs_dir / "tensorboard") if args.tensorboard else None,
        verbose=1,
        seed=args.seed,
        device="auto",
    )

    print(f"Observación: {train_env.observation_space}")
    print(f"Acciones: {train_env.action_space.n}")
    print("Extractor: Conv2D(1 -> 16, kernel=3x3) + MaxPool + AdaptiveAvgPool")
    print("Capas densas ocultas: 256 -> 256")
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
