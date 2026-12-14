from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN

from environments.gym_wrapper import GameOfLifeGymEnv


AGENTS = ("DQN", "Random", "No intervention")


def get_noop_action(env) -> int:
    """Obtiene la acción no-op tanto desde el wrapper como desde el entorno base."""
    if hasattr(env, "no_op_action"):
        return int(env.no_op_action)

    base_env = env.unwrapped
    if hasattr(base_env, "no_op_action"):
        return int(base_env.no_op_action)

    # En esta implementación, no-op es la última acción del espacio discreto.
    return int(env.action_space.n - 1)


def make_env(args):
    return GameOfLifeGymEnv(
        grid_size=args.grid_size,
        density=args.density,
        max_generations=args.max_generations,
    )


def run_episode(env, agent_name, seed, model=None):
    """
    Ejecuta un episodio y devuelve métricas y trayectorias.
    Los agentes reciben el mismo seed para partir del mismo tablero.
    """
    obs, _ = env.reset(seed=seed)
    noop_action = get_noop_action(env)
    rng = np.random.default_rng(seed + 1_000_003)

    rewards = []
    densities = []
    alive_counts = []
    interventions = 0

    terminated = False
    truncated = False

    while not (terminated or truncated):
        if agent_name == "DQN":
            action, _ = model.predict(obs, deterministic=True)
            action = int(np.asarray(action).item())
        elif agent_name == "Random":
            action = int(rng.integers(env.action_space.n))
        elif agent_name == "No intervention":
            action = noop_action
        else:
            raise ValueError(f"Agente desconocido: {agent_name}")

        if action != noop_action:
            interventions += 1

        obs, reward, terminated, truncated, _ = env.step(action)

        obs_array = np.asarray(obs)
        rewards.append(float(reward))
        alive_counts.append(int(obs_array.sum()))
        densities.append(float(obs_array.mean()))

    return {
        "return": float(np.sum(rewards)),
        "mean_reward_per_generation": float(np.mean(rewards)) if rewards else 0.0,
        "episode_length": len(rewards),
        "mean_density": float(np.mean(densities)) if densities else 0.0,
        "final_density": float(densities[-1]) if densities else 0.0,
        "max_density": float(np.max(densities)) if densities else 0.0,
        "final_alive": int(alive_counts[-1]) if alive_counts else 0,
        "interventions": interventions,
        "extinction": bool(terminated),
        "time_limit": bool(truncated),
        "rewards_by_generation": rewards,
        "density_by_generation": densities,
        "alive_by_generation": alive_counts,
    }


def evaluate(args):
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"No se encontró el modelo DQN: {model_path}")

    env = make_env(args)
    model = DQN.load(str(model_path), device="auto")

    episode_rows = []
    trajectories = {agent: [] for agent in AGENTS}

    print(f"\nEvaluando {args.episodes} episodios por agente")
    print(f"Entorno: {args.grid_size}x{args.grid_size}, "
          f"density={args.density}, max_generations={args.max_generations}\n")

    for episode in range(args.episodes):
        seed = args.seed + episode
        print(f"Episodio {episode + 1}/{args.episodes} (seed={seed})")

        for agent in AGENTS:
            result = run_episode(
                env=env,
                agent_name=agent,
                seed=seed,
                model=model if agent == "DQN" else None,
            )

            trajectories[agent].append({
                "rewards": result.pop("rewards_by_generation"),
                "densities": result.pop("density_by_generation"),
                "alive": result.pop("alive_by_generation"),
            })

            row = {
                "episode": episode + 1,
                "seed": seed,
                "agent": agent,
                **result,
            }
            episode_rows.append(row)

            print(
                f"  {agent:16s} | return={row['return']:.3f} | "
                f"mean density={row['mean_density']:.3f} | "
                f"final density={row['final_density']:.3f} | "
                f"steps={row['episode_length']} | "
                f"interventions={row['interventions']}"
            )

    env.close()
    return episode_rows, trajectories


def write_episode_csv(rows, output_dir):
    path = output_dir / "evaluation_episodes.csv"
    fields = [
        "episode", "seed", "agent", "return",
        "mean_reward_per_generation", "episode_length",
        "mean_density", "final_density", "max_density",
        "final_alive", "interventions", "extinction", "time_limit",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})
    print(f"\nResultados por episodio: {path}")


def write_summary_csv(rows, output_dir):
    path = output_dir / "evaluation_summary.csv"
    fields = [
        "agent", "episodes",
        "return_mean", "return_std",
        "mean_reward_per_generation_mean",
        "mean_reward_per_generation_std",
        "mean_density_mean", "mean_density_std",
        "final_density_mean", "final_density_std",
        "max_density_mean", "max_density_std",
        "episode_length_mean", "episode_length_std",
        "interventions_mean", "extinction_rate",
    ]

    summary_rows = []
    for agent in AGENTS:
        data = [r for r in rows if r["agent"] == agent]

        def values(key):
            return np.asarray([r[key] for r in data], dtype=float)

        returns = values("return")
        mean_rewards = values("mean_reward_per_generation")
        mean_density = values("mean_density")
        final_density = values("final_density")
        max_density = values("max_density")
        lengths = values("episode_length")
        interventions = values("interventions")
        extinction_rate = float(np.mean([r["extinction"] for r in data]))

        summary_rows.append({
            "agent": agent,
            "episodes": len(data),
            "return_mean": returns.mean(),
            "return_std": returns.std(ddof=1) if len(data) > 1 else 0.0,
            "mean_reward_per_generation_mean": mean_rewards.mean(),
            "mean_reward_per_generation_std": mean_rewards.std(ddof=1) if len(data) > 1 else 0.0,
            "mean_density_mean": mean_density.mean(),
            "mean_density_std": mean_density.std(ddof=1) if len(data) > 1 else 0.0,
            "final_density_mean": final_density.mean(),
            "final_density_std": final_density.std(ddof=1) if len(data) > 1 else 0.0,
            "max_density_mean": max_density.mean(),
            "max_density_std": max_density.std(ddof=1) if len(data) > 1 else 0.0,
            "episode_length_mean": lengths.mean(),
            "episode_length_std": lengths.std(ddof=1) if len(data) > 1 else 0.0,
            "interventions_mean": interventions.mean(),
            "extinction_rate": extinction_rate,
        })

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"Resumen estadístico: {path}")

    print("\nRESUMEN (media ± desviación estándar)")
    print("-" * 82)
    print(f"{'Agente':<18} {'Retorno':<22} {'Densidad media':<22} {'Densidad final':<22}")
    for r in summary_rows:
        print(
            f"{r['agent']:<18} "
            f"{r['return_mean']:.3f} ± {r['return_std']:.3f}       "
            f"{r['mean_density_mean']:.3f} ± {r['mean_density_std']:.3f}       "
            f"{r['final_density_mean']:.3f} ± {r['final_density_std']:.3f}"
        )
    print("-" * 82)


def plot_episode_returns(rows, output_dir):
    """Retorno por episodio y distribución de retornos."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 9))

    data_by_agent = {}
    for agent in AGENTS:
        data = sorted(
            [r for r in rows if r["agent"] == agent],
            key=lambda x: x["episode"],
        )
        episodes = np.asarray([r["episode"] for r in data])
        returns = np.asarray([r["return"] for r in data], dtype=float)
        data_by_agent[agent] = returns

        axes[0].plot(episodes, returns, marker=".", alpha=0.65, label=agent)
        mean = returns.mean()
        axes[0].axhline(mean, linestyle="--", alpha=0.65)

    axes[0].set_title("Recompensa acumulada por episodio")
    axes[0].set_xlabel("Episodio")
    axes[0].set_ylabel("Recompensa acumulada")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].boxplot(
        [data_by_agent[a] for a in AGENTS],
        tick_labels=list(AGENTS),
        showmeans=True,
    )
    axes[1].set_title("Distribución de recompensa entre episodios")
    axes[1].set_ylabel("Recompensa acumulada")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = output_dir / "01_reward_comparison.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Gráfica: {path}")


def plot_density_trajectories(trajectories, output_dir):
    """Densidad celular media por generación con banda de ±1 desviación estándar."""
    fig, ax = plt.subplots(figsize=(11, 6))

    for agent in AGENTS:
        curves = [item["densities"] for item in trajectories[agent]]
        max_len = max(len(curve) for curve in curves)

        matrix = np.full((len(curves), max_len), np.nan)
        for i, curve in enumerate(curves):
            matrix[i, :len(curve)] = curve

        x = np.arange(1, max_len + 1)
        mean = np.nanmean(matrix, axis=0)
        std = np.nanstd(matrix, axis=0, ddof=1) if len(curves) > 1 else np.zeros(max_len)

        ax.plot(x, mean, linewidth=2, label=agent)
        ax.fill_between(
            x,
            np.maximum(0, mean - std),
            np.minimum(1, mean + std),
            alpha=0.15,
        )

    ax.set_title("Evolución de la densidad celular por generación")
    ax.set_xlabel("Generación")
    ax.set_ylabel("Densidad celular (fracción de células vivas)")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    path = output_dir / "02_density_over_generations.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Gráfica: {path}")


def plot_density_distributions(rows, output_dir):
    """Compara densidad promedio durante el episodio y densidad final."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, key, title in [
        (axes[0], "mean_density", "Densidad media durante el episodio"),
        (axes[1], "final_density", "Densidad celular al finalizar"),
    ]:
        values = [
            [r[key] for r in rows if r["agent"] == agent]
            for agent in AGENTS
        ]
        ax.boxplot(values, tick_labels=list(AGENTS), showmeans=True)
        ax.set_title(title)
        ax.set_ylabel("Densidad celular")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = output_dir / "03_density_distributions.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Gráfica: {path}")


def plot_interventions_and_survival(rows, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    intervention_values = [
        [r["interventions"] for r in rows if r["agent"] == agent]
        for agent in AGENTS
    ]
    axes[0].boxplot(
        intervention_values,
        tick_labels=list(AGENTS),
        showmeans=True,
    )
    axes[0].set_title("Intervenciones por episodio")
    axes[0].set_ylabel("Número de intervenciones")
    axes[0].grid(axis="y", alpha=0.3)

    extinction_rates = [
        np.mean([r["extinction"] for r in rows if r["agent"] == agent])
        for agent in AGENTS
    ]
    axes[1].bar(AGENTS, extinction_rates)
    axes[1].set_title("Tasa de extinción")
    axes[1].set_ylabel("Proporción de episodios extinguidos")
    axes[1].set_ylim(0, 1)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = output_dir / "04_interventions_extinction.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Gráfica: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Evalúa DQN, Random y No intervention durante episodios comparables."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="results/dqn/models/best/best_model.zip",
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--density", type=float, default=0.2)
    parser.add_argument("--max-generations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=str,
        default="results/dqn/comparison_50_episodes",
    )
    args = parser.parse_args()

    if args.episodes < 2:
        parser.error("--episodes debe ser al menos 2 para calcular desviación estándar.")
    if args.grid_size < 3:
        parser.error("--grid-size debe ser >= 3.")
    if not 0 <= args.density <= 1:
        parser.error("--density debe estar entre 0 y 1.")
    if args.max_generations <= 0:
        parser.error("--max-generations debe ser positivo.")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, trajectories = evaluate(args)
    write_episode_csv(rows, output_dir)
    write_summary_csv(rows, output_dir)

    plot_episode_returns(rows, output_dir)
    plot_density_trajectories(trajectories, output_dir)
    plot_density_distributions(rows, output_dir)
    plot_interventions_and_survival(rows, output_dir)

    print(f"\nEvaluación terminada. Resultados en: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
