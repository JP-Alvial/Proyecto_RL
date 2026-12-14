"""Compara política aleatoria contra política sin intervención.

Genera CSV y gráfica de retorno total por episodio, además de recompensa
promedio por generación. Ambas políticas parten de la misma semilla inicial
en cada episodio para facilitar la comparación.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from environments.gym_wrapper import GameOfLifeGymEnv


def run_episode(env, policy: str, episode_seed: int, action_rng):
    obs, _ = env.reset(seed=episode_seed)
    total_reward = 0.0
    rewards = []
    done = False

    while not done:
        if policy == "random":
            action = int(action_rng.integers(env.action_space.n))
        elif policy == "no_intervention":
            action = env.no_op_action
        else:
            raise ValueError(f"Política desconocida: {policy}")

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        rewards.append(reward)
        done = terminated or truncated

    return {
        "episode_return": total_reward,
        "mean_reward_per_step": float(np.mean(rewards)) if rewards else 0.0,
        "episode_length": len(rewards),
        "final_alive": int(obs.sum()),
        "final_density": float(obs.mean()),
    }


def moving_average(values, window):
    values = np.asarray(values, dtype=float)
    if len(values) < window:
        return np.arange(1, len(values) + 1), values
    means = np.convolve(values, np.ones(window) / window, mode="valid")
    return np.arange(window, len(values) + 1), means


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--density", type=float, default=0.2)
    parser.add_argument("--max-generations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes debe ser >= 1")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = GameOfLifeGymEnv(
        grid_size=args.grid_size,
        density=args.density,
        max_generations=args.max_generations,
    )

    policies = ("random", "no_intervention")
    results = {policy: [] for policy in policies}

    for episode in range(args.episodes):
        # Igual configuración inicial para ambas políticas en cada episodio.
        episode_seed = args.seed + episode

        for policy_index, policy in enumerate(policies):
            action_rng = np.random.default_rng(
                args.seed + 1_000_000 + episode * 10 + policy_index
            )
            metrics = run_episode(env, policy, episode_seed, action_rng)
            metrics["episode"] = episode + 1
            metrics["policy"] = policy
            results[policy].append(metrics)

        if (episode + 1) % max(1, args.episodes // 10) == 0:
            print(f"Episodio {episode + 1}/{args.episodes}")

    env.close()

    csv_path = output_dir / "baseline_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "episode", "policy", "episode_return", "mean_reward_per_step",
            "episode_length", "final_alive", "final_density"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for policy in policies:
            writer.writerows(results[policy])

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for policy in policies:
        returns = [row["episode_return"] for row in results[policy]]
        axes[0].plot(np.arange(1, len(returns) + 1), returns,
                     alpha=0.25, label=f"{policy} (episodios)")
        x, smooth = moving_average(returns, args.window)
        axes[0].plot(x, smooth, linewidth=2,
                     label=f"{policy} (media móvil {args.window})")

        mean_rewards = [
            row["mean_reward_per_step"] for row in results[policy]
        ]
        axes[1].plot(np.arange(1, len(mean_rewards) + 1), mean_rewards,
                     alpha=0.8, label=policy)

    axes[0].set_title("Retorno acumulado por episodio")
    axes[0].set_ylabel("Episode return")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Recompensa media por generación")
    axes[1].set_xlabel("Episodio")
    axes[1].set_ylabel("Mean reward per step")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    plot_path = output_dir / "reward_vs_episode.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)

    print("\nResultados:")
    for policy in policies:
        returns = [row["episode_return"] for row in results[policy]]
        means = [row["mean_reward_per_step"] for row in results[policy]]
        print(
            f"{policy:18s} | retorno medio={np.mean(returns):.3f} "
            f"+/- {np.std(returns):.3f} | recompensa/generación="
            f"{np.mean(means):.3f}"
        )

    print(f"\nCSV: {csv_path}")
    print(f"Gráfica: {plot_path}")


if __name__ == "__main__":
    main()
