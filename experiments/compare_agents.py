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
from experiments.ppo import PPOAgent                                  

AGENTS = ["dqn", "ppo", "random", "noop"]                             


def create_env(args):
    return GameOfLifeGymEnv(
        grid_size=args.grid_size,
        density=args.density,
        max_generations=args.max_generations
    )


def run_episode(env, agent, model=None, seed=42):
    """
    Ejecuta un episodio de un agente.

    agent:
        - dqn
        - ppo
        - random
        - noop
    """

    obs, info = env.reset(seed=seed)

    total_reward = 0.0
    rewards = []
    interventions = 0

    terminated = False
    truncated = False

    rng = np.random.default_rng(seed)

    while not (terminated or truncated):

        if agent == "dqn":
            action, _ = model.predict(
                obs,
                deterministic=True
            )
            action = int(action)

        elif agent == "ppo":                                           
            action = model.predict(obs)                               

        elif agent == "random":
            action = int(
                rng.integers(env.action_space.n)
            )

        elif agent == "noop":
            action = env.no_op_action

        else:
            raise ValueError(f"Agente desconocido: {agent}")

        if action != env.no_op_action:
            interventions += 1

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += float(reward)
        rewards.append(float(reward))

    return {
        "return": total_reward,
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "episode_length": len(rewards),
        "final_alive": int(obs.sum()),
        "final_density": float(obs.mean()),
        "interventions": interventions,
        "extinction": bool(terminated),
        "time_limit": bool(truncated)
    }


def evaluate_agents(args):

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    env = create_env(args)

    dqn_model = DQN.load(                                              
        args.model,
        device="auto"
    )

    ppo_model = PPOAgent.load(args.ppo_model, device="auto")           

    models = {"dqn": dqn_model, "ppo": ppo_model}                 

    results = []

    print("\nEvaluando agentes...\n")

    for episode in range(args.episodes):

        seed = args.seed + episode

        print(
            f"Episode {episode + 1}/{args.episodes}"
        )

        for agent in AGENTS:                                           
            result = run_episode(
                env=env,
                agent=agent,
                model=models.get(agent),                               
                seed=seed
            )

            result["episode"] = episode + 1
            result["agent"] = agent

            results.append(result)

            print(
                f"  {agent.upper():8s} | "
                f"Reward: {result['return']:.3f} | "
                f"Steps: {result['episode_length']:3d} | "
                f"Alive: {result['final_alive']:3d} | "
                f"Interventions: {result['interventions']}"
            )

    env.close()

    return results


def save_csv(results, output_dir):

    csv_path = output_dir / "agent_comparison.csv"

    fieldnames = [
        "episode",
        "agent",
        "return",
        "mean_reward",
        "episode_length",
        "final_alive",
        "final_density",
        "interventions",
        "extinction",
        "time_limit"
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

    print(f"\nCSV guardado en: {csv_path}")


def plot_results(results, output_dir, window):

    labels = {
        "dqn": "DQN",
        "ppo": "PPO",                                                  
        "random": "Random",
        "noop": "No intervention"
    }

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 9),
        sharex=True
    )

    for agent in AGENTS:                                               

        agent_data = [
            r for r in results
            if r["agent"] == agent
        ]

        episodes = np.array([
            r["episode"] for r in agent_data
        ])

        returns = np.array([
            r["return"] for r in agent_data
        ])

        # Recompensa acumulada por episodio.
        axes[0].plot(
            episodes,
            returns,
            alpha=0.25
        )

        # Media móvil.
        if len(returns) >= window:

            moving_average = np.convolve(
                returns,
                np.ones(window) / window,
                mode="valid"
            )

            axes[0].plot(
                episodes[window - 1:],
                moving_average,
                linewidth=2,
                label=f"{labels[agent]} (media móvil)"
            )

        else:

            axes[0].plot(
                episodes,
                returns,
                linewidth=2,
                label=labels[agent]
            )

        # Recompensa media por generación.
        mean_rewards = np.array([
            r["mean_reward"] for r in agent_data
        ])

        axes[1].plot(
            episodes,
            mean_rewards,
            linewidth=2,
            label=labels[agent]
        )

    axes[0].set_title(
        "Comparación de agentes: recompensa acumulada"
    )

    axes[0].set_ylabel(
        "Recompensa acumulada"
    )

    axes[1].set_title(
        "Recompensa media por generación"
    )

    axes[1].set_xlabel(
        "Episodio"
    )

    axes[1].set_ylabel(
        "Recompensa media"
    )

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()

    fig.tight_layout()

    path = output_dir / "reward_comparison.png"

    fig.savefig(
        path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Gráfica guardada en: {path}")


def print_summary(results):

    print("\n" + "=" * 65)
    print("RESUMEN DE EVALUACIÓN")
    print("=" * 65)

    print(
        f"{'Agente':<15}"
        f"{'Reward medio':<17}"
        f"{'Desv. estándar':<18}"
        f"{'Intervenciones':<15}"
    )

    for agent in AGENTS:                                              

        data = [
            r for r in results
            if r["agent"] == agent
        ]

        returns = np.array([
            r["return"] for r in data
        ])

        interventions = np.mean([
            r["interventions"] for r in data
        ])

        print(
            f"{agent:<15}"
            f"{returns.mean():<17.3f}"
            f"{returns.std():<18.3f}"
            f"{interventions:<15.2f}"
        )

    print("=" * 65)


def main():

    parser = argparse.ArgumentParser(
        description="Comparación DQN vs PPO vs Random vs No-op"       
    )

    parser.add_argument(
        "--model",
        type=str,
        default="results/dqn/models/best/best_model.zip"
    )

    parser.add_argument(                                               
        "--ppo-model",
        type=str,
        default="results/ppo/models/best/best_model.pt"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=100
    )

    parser.add_argument(
        "--grid-size",
        type=int,
        default=10
    )

    parser.add_argument(
        "--density",
        type=float,
        default=0.2
    )

    parser.add_argument(
        "--max-generations",
        type=int,
        default=100
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--window",
        type=int,
        default=10
    )

    parser.add_argument(
        "--output",
        type=str,
        default="results/comparison"                                  
    )

    args = parser.parse_args()

    if args.episodes <= 0:
        parser.error("--episodes debe ser positivo")

    if args.window <= 0:
        parser.error("--window debe ser positivo")

    if not Path(args.model).exists():
        parser.error(f"No se encontró el modelo: {args.model}")

    if not Path(args.ppo_model).exists():                              
        parser.error(f"No se encontró el modelo PPO: {args.ppo_model}")

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = evaluate_agents(args)

    save_csv(results, output_dir)

    plot_results(
        results,
        output_dir,
        args.window
    )

    print_summary(results)


if __name__ == "__main__":
    main()