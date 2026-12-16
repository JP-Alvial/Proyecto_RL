from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import set_random_seed

from environments.gym_wrapper import GameOfLifeGymEnv


class TemporalObservationWrapper(gym.Wrapper):
    """Entrega una secuencia con las últimas T observaciones del tablero."""

    def __init__(self, env: gym.Env, history_length: int = 4):
        super().__init__(env)
        if history_length < 1:
            raise ValueError("history_length debe ser >= 1")

        self.history_length = history_length
        self.history = deque(maxlen=history_length)

        base_shape = env.observation_space.shape
        if len(base_shape) != 2:
            raise ValueError(
                f"Se esperaba observación 2D, se recibió {base_shape}"
            )

        self.observation_space = spaces.Box(
            low=0,
            high=1,
            shape=(history_length, *base_shape),
            dtype=np.int8,
        )

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.history.clear()
        # Completa la ventana inicial repitiendo el primer tablero.
        for _ in range(self.history_length):
            self.history.append(np.asarray(obs, dtype=np.int8).copy())
        return self._get_observation(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.history.append(np.asarray(obs, dtype=np.int8).copy())
        return (
            self._get_observation(),
            reward,
            terminated,
            truncated,
            info,
        )

    def _get_observation(self):
        return np.stack(tuple(self.history), axis=0).astype(np.int8)


class CNNLSTMExtractor(BaseFeaturesExtractor):
    """
    Extractor CNN-LSTM para tableros de Game of Life.

    La CNN extrae características espaciales de cada tablero (20x20).
    La LSTM procesa en orden las características de los últimos T tableros.
    """

    def __init__(
        self,
        observation_space: spaces.Box,
        features_dim: int = 128,
        lstm_hidden_size: int = 128,
    ):
        super().__init__(observation_space, features_dim)

        if len(observation_space.shape) != 3:
            raise ValueError(
                "CNNLSTMExtractor espera observaciones con forma "
                "(history_length, height, width), pero recibió "
                f"{observation_space.shape}."
            )

        self.history_length, self.height, self.width = observation_space.shape

        # CNN espacial: procesa cada generación como una imagen de un canal.
        # No se redimensiona el tablero: se conserva su resolución original.
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 5)),
            nn.Flatten(),
        )

        cnn_features_dim = 64 * 5 * 5

        # LSTM temporal: recibe una secuencia de vectores CNN, uno por tablero.
        self.lstm = nn.LSTM(
            input_size=cnn_features_dim,
            hidden_size=lstm_hidden_size,
            num_layers=1,
            batch_first=True,
        )

        self.projection = nn.Sequential(
            nn.Linear(lstm_hidden_size, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        # Entrada: (batch, history_length, height, width).
        if observations.ndim != 4:
            raise ValueError(
                "Se esperaba un tensor 4D "
                "(batch, tiempo, alto, ancho), pero se recibió "
                f"{tuple(observations.shape)}."
            )

        batch_size, history, height, width = observations.shape

        if (history, height, width) != (
            self.history_length, self.height, self.width
        ):
            raise ValueError(
                "Dimensiones temporales/espaciales inesperadas: "
                f"{tuple(observations.shape)}; se esperaba por muestra "
                f"{(self.history_length, self.height, self.width)}."
            )

        # Cada tablero se procesa como una imagen independiente.
        x = observations.reshape(
            batch_size * history, 1, height, width
        ).float()

        # Características espaciales por generación.
        x = self.cnn(x)

        # Reconstruye la secuencia: (batch, tiempo, características CNN).
        x = x.reshape(batch_size, history, -1)

        # La LSTM modela la evolución temporal del tablero.
        lstm_output, _ = self.lstm(x)

        # Usa la salida correspondiente a la generación más reciente.
        x = lstm_output[:, -1, :]

        return self.projection(x)


def build_env(args, seed: int, monitor_path: Path):
    env = GameOfLifeGymEnv(
        grid_size=args.grid_size,
        density=args.density,
        max_generations=args.max_generations,
    )
    env = TemporalObservationWrapper(
        env,
        history_length=args.history_length,
    )
    env = Monitor(env, filename=str(monitor_path))
    env.reset(seed=seed)
    return env


def plot_logs(log_dir: Path, output_dir: Path, window: int):
    try:
        x, y = ts2xy(load_results(str(log_dir / "train")), "episodes")
        if len(y) > 0:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(x, y, alpha=0.3, label="Retorno por episodio")

            if len(y) >= window:
                moving_average = np.convolve(
                    y, np.ones(window) / window, mode="valid"
                )
                ax.plot(
                    x[window - 1:],
                    moving_average,
                    linewidth=2,
                    label=f"Media móvil ({window})",
                )

            ax.set(
                title="CNN-LSTM-DQN 20x20: recompensa por episodio",
                xlabel="Episodio",
                ylabel="Retorno acumulado",
            )
            ax.grid(alpha=0.3)
            ax.legend()
            fig.tight_layout()
            fig.savefig(
                output_dir / "cnn_lstm_reward_vs_episode.png",
                dpi=130,
            )
            plt.close(fig)
    except (FileNotFoundError, ValueError) as exc:
        print("No se pudo crear la gráfica de entrenamiento:", exc)

    eval_file = log_dir / "evaluations.npz"
    if eval_file.exists():
        data = np.load(eval_file)
        timesteps = data["timesteps"]
        results = data["results"]
        mean_returns = results.mean(axis=1)
        std_returns = results.std(axis=1)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(
            timesteps,
            mean_returns,
            marker="o",
            label="Retorno medio de evaluación",
        )
        ax.fill_between(
            timesteps,
            mean_returns - std_returns,
            mean_returns + std_returns,
            alpha=0.2,
        )
        ax.set(
            title="CNN-LSTM-DQN 20x20: evaluación durante entrenamiento",
            xlabel="Timesteps",
            ylabel="Retorno medio",
        )
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            output_dir / "cnn_lstm_evaluation_vs_timesteps.png",
            dpi=130,
        )
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Entrenamiento DQN con extractor CNN-LSTM."
    )

    parser.add_argument("--total-timesteps", type=int, default=200_000)
    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--density", type=float, default=0.2)
    parser.add_argument("--max-generations", type=int, default=100)
    parser.add_argument("--history-length", type=int, default=4)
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

    parser.add_argument("--output", default="results/cnn_lstm_dqn")
    parser.add_argument("--tensorboard", action="store_true")

    args = parser.parse_args()

    if args.total_timesteps <= 0:
        parser.error("total-timesteps debe ser positivo")
    if args.grid_size < 3:
        parser.error("grid-size debe ser >= 3")
    if not 0.0 <= args.density <= 1.0:
        parser.error("density debe estar entre 0 y 1")
    if args.history_length < 1:
        parser.error("history-length debe ser >= 1")
    if args.eval_freq <= 0 or args.eval_episodes <= 0:
        parser.error("eval-freq y eval-episodes deben ser positivos")
    if args.window < 1:
        parser.error("window debe ser >= 1")

    set_random_seed(args.seed)

    output_dir = Path(args.output)
    logs_dir = output_dir / "logs"
    models_dir = output_dir / "models"
    train_log_dir = logs_dir / "train"
    eval_log_dir = logs_dir / "eval"
    best_model_dir = models_dir / "best"

    for directory in (train_log_dir, eval_log_dir, best_model_dir):
        directory.mkdir(parents=True, exist_ok=True)

    train_env = build_env(
        args, args.seed, train_log_dir / "monitor.csv"
    )
    eval_env = build_env(
        args, args.seed + 10_000, eval_log_dir / "monitor.csv"
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_model_dir),
        log_path=str(logs_dir),
        eval_freq=max(args.eval_freq, 1),
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
    )

    policy_kwargs = {
        "features_extractor_class": CNNLSTMExtractor,
        "features_extractor_kwargs": {
            "features_dim": 128,
            "lstm_hidden_size": 128,
        },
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
        tensorboard_log=(
            str(logs_dir / "tensorboard") if args.tensorboard else None
        ),
        verbose=1,
        seed=args.seed,
        device="auto",
    )

    print("\n========== CNN-LSTM-DQN ==========")
    print("Observación:", train_env.observation_space)
    print("Ventana temporal:", args.history_length, "generaciones")
    print("Acciones:", train_env.action_space.n)
    print("Dispositivo:", model.device)
    print("Timesteps:", f"{args.total_timesteps:,}")
    print("Salida:", output_dir)
    print("==================================\n")

    try:
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=eval_callback,
            log_interval=10,
            progress_bar=True,
            tb_log_name="CNN_LSTM_DQN_GameOfLife",
        )

        final_model_path = models_dir / "cnn_lstm_dqn_final"
        model.save(str(final_model_path))
        plot_logs(logs_dir, output_dir, args.window)

        print("\nEntrenamiento finalizado.")
        print("Modelo final:", str(final_model_path) + ".zip")
        print("Mejor modelo:", best_model_dir / "best_model.zip")
        print("Resultados:", output_dir)

    finally:
        train_env.close()
        eval_env.close()


if __name__ == "__main__":
    main()
