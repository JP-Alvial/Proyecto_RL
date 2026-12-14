#!/usr/bin/env python3
"""
Evalúa tres políticas en Game of Life:
  1) DQN entrenado
  2) Acción aleatoria
  3) Sin intervención (no-op)

Calcula recompensa y densidad celular por generación, promediadas sobre
N episodios. Las generaciones que no se alcanzan porque el episodio termina
antes se guardan como NaN y no se consideran en el promedio de esa generación.

Ejemplo:
python -m experiments.evaluate_dqn \
    --model results/dqn/models/best/best_model.zip \
    --episodes 50 \
    --grid-size 10 \
    --density 0.2 \
    --max-generations 100 \
    --seed 42

Para evaluar 100 episodios, cambia --episodes 50 por --episodes 100.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN

from environments.gym_wrapper import GameOfLifeGymEnv


AGENTS = ("DQN", "Aleatorio", "Sin intervención")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compara recompensa y densidad por generación para DQN, "
                    "acción aleatoria y no-op."
    )
    parser.add_argument("--model", type=str, required=True,
                        help="Ruta al modelo DQN (.zip).")
    parser.add_argument("--episodes", type=int, default=50,
                        help="Cantidad de episodios de evaluación (default: 50).")
    parser.add_argument("--grid-size", type=int, default=10)
    parser.add_argument("--density", type=float, default=0.2,
                        help="Densidad inicial usada por el entorno.")
    parser.add_argument("--max-generations", type=int, default=100,
                        help="Máximo de generaciones por episodio.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str,
                        default="results/dqn/generation_comparison")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def get_noop_action(env: Any) -> int:
    """Obtiene la acción no-op desde el wrapper o usa la última acción."""
    candidates = (
        getattr(env, "no_op_action", None),
        getattr(getattr(env, "unwrapped", None), "no_op_action", None),
    )
    for candidate in candidates:
        if candidate is not None:
            return int(candidate)
    # En este proyecto la última acción del espacio está reservada para no-op.
    return int(env.action_space.n - 1)


def observation_density(observation: Any) -> float:
    """Calcula la fracción de células vivas de la observación."""
    if isinstance(observation, dict):
        # Compatibilidad por si el wrapper devuelve una observación tipo dict.
        observation = next(iter(observation.values()))
    array = np.asarray(observation)
    return float(np.mean(array > 0))


def scalar_action(action: Any) -> int:
    """Convierte la acción de SB3/NumPy a un entero Python."""
    return int(np.asarray(action).reshape(-1)[0])


def run_episode(
    env: Any,
    agent_name: str,
    model: DQN | None,
    episode_seed: int,
    random_rng: np.random.Generator,
    max_generations: int,
    noop_action: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Ejecuta un episodio y devuelve recompensa y densidad por generación."""
    obs, _ = env.reset(seed=episode_seed)

    rewards = np.full(max_generations, np.nan, dtype=float)
    densities = np.full(max_generations, np.nan, dtype=float)

    for generation in range(max_generations):
        if agent_name == "DQN":
            assert model is not None
            action, _ = model.predict(obs, deterministic=True)
            action = scalar_action(action)
        elif agent_name == "Aleatorio":
            action = int(random_rng.integers(env.action_space.n))
        else:
            action = noop_action

        obs, reward, terminated, truncated, _ = env.step(action)

        rewards[generation] = float(reward)
        densities[generation] = observation_density(obs)

        if terminated or truncated:
            break

    return rewards, densities


def evaluate(args: argparse.Namespace) -> tuple[dict, dict]:
    if args.episodes < 1:
        raise ValueError("--episodes debe ser al menos 1.")
    if args.max_generations < 1:
        raise ValueError("--max-generations debe ser al menos 1.")

    model = DQN.load(args.model, device=args.device)
    env = GameOfLifeGymEnv(
        grid_size=args.grid_size,
        density=args.density,
        max_generations=args.max_generations,
    )
    noop_action = get_noop_action(env)

    # Forma: (agente, episodio, generación)
    rewards_all = {
        name: np.full((args.episodes, args.max_generations), np.nan)
        for name in AGENTS
    }
    densities_all = {
        name: np.full((args.episodes, args.max_generations), np.nan)
        for name in AGENTS
    }

    for episode in range(args.episodes):
        # La misma semilla por episodio permite que los tres agentes partan
        # del mismo tablero inicial (si el entorno respeta reset(seed=...)).
        episode_seed = args.seed + episode

        for agent_index, agent_name in enumerate(AGENTS):
            # RNG independiente y reproducible para la política aleatoria.
            random_rng = np.random.default_rng(
                args.seed + 1_000_003 + episode * 101 + agent_index
            )
            rewards, densities = run_episode(
                env=env,
                agent_name=agent_name,
                model=model if agent_name == "DQN" else None,
                episode_seed=episode_seed,
                random_rng=random_rng,
                max_generations=args.max_generations,
                noop_action=noop_action,
            )
            rewards_all[agent_name][episode] = rewards
            densities_all[agent_name][episode] = densities

        print(f"Episodio {episode + 1}/{args.episodes} evaluado.")

    env.close()
    return rewards_all, densities_all


def mean_std_by_generation(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Media, desviación estándar muestral y cantidad de episodios válidos."""
    count = np.sum(np.isfinite(values), axis=0)
    mean = np.full(values.shape[1], np.nan)
    std = np.full(values.shape[1], np.nan)

    for generation in range(values.shape[1]):
        valid = values[:, generation]
        valid = valid[np.isfinite(valid)]
        if valid.size:
            mean[generation] = np.mean(valid)
        if valid.size >= 2:
            std[generation] = np.std(valid, ddof=1)
        elif valid.size == 1:
            std[generation] = 0.0

    return mean, std, count


def save_csv(
    output_dir: Path,
    rewards_all: dict,
    densities_all: dict,
) -> None:
    """Guarda datos individuales y estadísticas agregadas."""
    raw_path = output_dir / "datos_por_episodio_generacion.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["agente", "episodio", "generacion", "recompensa", "densidad"])
        for agent in AGENTS:
            for episode in range(rewards_all[agent].shape[0]):
                for generation in range(rewards_all[agent].shape[1]):
                    reward = rewards_all[agent][episode, generation]
                    density = densities_all[agent][episode, generation]
                    if np.isfinite(reward) or np.isfinite(density):
                        writer.writerow([
                            agent, episode + 1, generation + 1,
                            reward if np.isfinite(reward) else "",
                            density if np.isfinite(density) else "",
                        ])

    summary_path = output_dir / "resumen_por_generacion.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "agente", "generacion",
            "recompensa_media", "recompensa_std", "episodios_recompensa",
            "densidad_media", "densidad_std", "episodios_densidad",
        ])
        for agent in AGENTS:
            r_mean, r_std, r_n = mean_std_by_generation(rewards_all[agent])
            d_mean, d_std, d_n = mean_std_by_generation(densities_all[agent])
            for index in range(len(r_mean)):
                writer.writerow([
                    agent, index + 1,
                    r_mean[index], r_std[index], r_n[index],
                    d_mean[index], d_std[index], d_n[index],
                ])


def plot_metric(
    output_dir: Path,
    all_values: dict,
    filename: str,
    title: str,
    ylabel: str,
) -> None:
    """Grafica la media por generación y una banda de ±1 desviación estándar."""
    fig, ax = plt.subplots(figsize=(11, 6))
    generations = np.arange(1, next(iter(all_values.values())).shape[1] + 1)

    for agent in AGENTS:
        mean, std, count = mean_std_by_generation(all_values[agent])
        valid = count > 0
        ax.plot(generations[valid], mean[valid], linewidth=2, label=agent)
        ax.fill_between(
            generations[valid],
            (mean - std)[valid],
            (mean + std)[valid],
            alpha=0.18,
        )

    ax.set_title(title)
    ax.set_xlabel("Generación")
    ax.set_ylabel(ylabel)
    ax.set_xlim(1, len(generations))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rewards_all, densities_all = evaluate(args)
    save_csv(output_dir, rewards_all, densities_all)

    plot_metric(
        output_dir,
        rewards_all,
        "01_recompensa_por_generacion.png",
        f"Recompensa media por generación ({args.episodes} episodios)",
        "Recompensa por generación",
    )
    plot_metric(
        output_dir,
        densities_all,
        "02_densidad_por_generacion.png",
        f"Densidad celular media por generación ({args.episodes} episodios)",
        "Densidad de células vivas",
    )

    print("\nEvaluación terminada.")
    print(f"Resultados guardados en: {output_dir.resolve()}")
    print("Gráficas:")
    print(f"  - {output_dir / '01_recompensa_por_generacion.png'}")
    print(f"  - {output_dir / '02_densidad_por_generacion.png'}")
    print("CSV:")
    print(f"  - {output_dir / 'resumen_por_generacion.csv'}")
    print(f"  - {output_dir / 'datos_por_episodio_generacion.csv'}")


if __name__ == "__main__":
    main()
