from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import load_results, ts2xy
from stable_baselines3.common.utils import set_random_seed
from environments.gym_wrapper import GameOfLifeGymEnv


def build_env(args, seed, monitor_path):
    env = GameOfLifeGymEnv(
        grid_size=args.grid_size, density=args.density,
        max_generations=args.max_generations
    )
    env = Monitor(env, filename=str(monitor_path))
    env.reset(seed=seed)
    return env


def plot_logs(log_dir, output_dir, window):
    try:
        x, y = ts2xy(load_results(str(log_dir / "train")), "episodes")
        if len(y):
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(x, y, alpha=0.3, label="Retorno por episodio")
            if len(y) >= window:
                ma = np.convolve(y, np.ones(window) / window, mode="valid")
                ax.plot(x[window-1:], ma, linewidth=2,
                        label=f"Media móvil ({window})")
            ax.set(title="DQN: reward vs episodio", xlabel="Episodio",
                   ylabel="Retorno acumulado")
            ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
            fig.savefig(output_dir / "dqn_reward_vs_episode.png", dpi=160)
            plt.close(fig)
    except (FileNotFoundError, ValueError) as exc:
        print("No se pudo crear la gráfica de entrenamiento:", exc)

    evfile = log_dir / "evaluations.npz"
    if evfile.exists():
        data = np.load(evfile)
        timesteps, results = data["timesteps"], data["results"]
        mean, std = results.mean(axis=1), results.std(axis=1)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(timesteps, mean, marker="o", label="Retorno medio evaluación")
        ax.fill_between(timesteps, mean-std, mean+std, alpha=.2)
        ax.set(title="DQN: evaluación durante entrenamiento",
               xlabel="Timesteps", ylabel="Retorno medio")
        ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
        fig.savefig(output_dir / "dqn_evaluation_vs_timesteps.png", dpi=160)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--total-timesteps", type=int, default=200_000)
    p.add_argument("--grid-size", type=int, default=10)
    p.add_argument("--density", type=float, default=.2)
    p.add_argument("--max-generations", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--buffer-size", type=int, default=100_000)
    p.add_argument("--learning-starts", type=int, default=5_000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--gamma", type=float, default=.99)
    p.add_argument("--train-freq", type=int, default=4)
    p.add_argument("--target-update-interval", type=int, default=1_000)
    p.add_argument("--exploration-fraction", type=float, default=.2)
    p.add_argument("--exploration-final-eps", type=float, default=.05)
    p.add_argument("--eval-freq", type=int, default=5_000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--window", type=int, default=20)
    p.add_argument("--output", default="results/dqn")
    p.add_argument("--tensorboard", action="store_true")
    a = p.parse_args()

    if a.total_timesteps <= 0 or a.grid_size < 3:
        p.error("total-timesteps debe ser positivo y grid-size >= 3")
    if a.eval_freq <= 0 or a.eval_episodes <= 0:
        p.error("eval-freq y eval-episodes deben ser positivos")

    set_random_seed(a.seed)
    out = Path(a.output)
    logs, models = out/"logs", out/"models"
    train_dir, eval_dir = logs/"train", logs/"eval"
    for d in (train_dir, eval_dir, models/"best"):
        d.mkdir(parents=True, exist_ok=True)

    train_env = build_env(a, a.seed, train_dir/"monitor.csv")
    eval_env = build_env(a, a.seed+10000, eval_dir/"monitor.csv")
    callback = EvalCallback(
        eval_env, best_model_save_path=str(models/"best"),
        log_path=str(logs), eval_freq=max(a.eval_freq, 1),
        n_eval_episodes=a.eval_episodes, deterministic=True
    )

    # MlpPolicy aplana N x N y estima Q para N*N acciones + no-op.
    model = DQN(
        "MlpPolicy", train_env, learning_rate=a.learning_rate,
        buffer_size=a.buffer_size, learning_starts=a.learning_starts,
        batch_size=a.batch_size, gamma=a.gamma, train_freq=a.train_freq,
        gradient_steps=1, target_update_interval=a.target_update_interval,
        exploration_fraction=a.exploration_fraction,
        exploration_final_eps=a.exploration_final_eps,
        policy_kwargs={"net_arch": [256, 256]},
        tensorboard_log=str(logs/"tensorboard") if a.tensorboard else None,
        verbose=1, seed=a.seed, device="auto"
    )

    print(f"Observación={train_env.observation_space}; acciones={train_env.action_space.n}")
    print(f"Entrenando {a.total_timesteps:,} timesteps en {model.device}")
    model.learn(total_timesteps=a.total_timesteps, callback=callback,
                log_interval=10, progress_bar=True, tb_log_name="DQN_GameOfLife")
    model.save(str(models/"dqn_final"))
    plot_logs(logs, out, a.window)
    train_env.close(); eval_env.close()
    print("Modelo final:", models/"dqn_final.zip")
    print("Mejor modelo:", models/"best"/"best_model.zip")
    print("Resultados:", out)


if __name__ == "__main__":
    main()
