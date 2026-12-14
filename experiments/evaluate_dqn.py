from __future__ import annotations
import argparse, csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN
from environments.gym_wrapper import GameOfLifeGymEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="results/dqn/models/best/best_model.zip")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--grid-size", type=int, default=10)
    p.add_argument("--density", type=float, default=.2)
    p.add_argument("--max-generations", type=int, default=100)
    p.add_argument("--seed", type=int, default=50000)
    p.add_argument("--render", action="store_true")
    p.add_argument("--output", default="results/dqn/evaluation")
    a = p.parse_args()
    if not Path(a.model).exists():
        raise FileNotFoundError(f"No existe {a.model}; entrena DQN primero.")

    env = GameOfLifeGymEnv(
        grid_size=a.grid_size, density=a.density,
        max_generations=a.max_generations,
        render_mode="human" if a.render else None
    )
    model = DQN.load(a.model, env=env, device="auto")
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    rows = []

    for ep in range(a.episodes):
        obs, _ = env.reset(seed=a.seed+ep)
        done, total, rewards, acts = False, 0., [], []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            action = int(action)
            obs, reward, term, trunc, info = env.step(action)
            done = term or trunc
            total += reward; rewards.append(reward); acts.append(action)
        rows.append({
            "episode": ep+1, "return": total,
            "mean_reward_per_step": float(np.mean(rewards)),
            "episode_length": len(rewards), "final_alive": int(obs.sum()),
            "final_density": float(obs.mean()),
            "extinction": bool(term), "time_limit": bool(trunc),
            "interventions": sum(x != env.no_op_action for x in acts)
        })
        print(f"Ep {ep+1:3d}: return={total:.3f}, length={len(rewards)}, "
              f"density_final={obs.mean():.3f}, interventions={rows[-1]['interventions']}")
    env.close()

    with (out/"dqn_evaluation.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    ep = np.arange(1, a.episodes+1)
    returns = np.array([r["return"] for r in rows])
    means = np.array([r["mean_reward_per_step"] for r in rows])
    fig, axes = plt.subplots(2, 1, figsize=(10, 8))
    axes[0].plot(ep, returns, marker="o")
    axes[0].axhline(returns.mean(), linestyle="--",
                    label=f"Media={returns.mean():.3f}")
    axes[0].set(title="DQN: retorno por episodio", xlabel="Episodio",
                ylabel="Retorno acumulado")
    axes[1].plot(ep, means, marker="o")
    axes[1].axhline(means.mean(), linestyle="--",
                    label=f"Media={means.mean():.3f}")
    axes[1].set(title="DQN: recompensa media por generación",
                xlabel="Episodio", ylabel="Recompensa media")
    for ax in axes:
        ax.grid(alpha=.3); ax.legend()
    fig.tight_layout()
    fig.savefig(out/"dqn_evaluation_reward.png", dpi=160)
    plt.close(fig)
    print(f"Retorno medio: {returns.mean():.3f} +/- {returns.std():.3f}")
    print("CSV y gráfica guardados en", out)


if __name__ == "__main__":
    main()
