from __future__ import annotations
import argparse, csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import DQN
from environments.gym_wrapper import GameOfLifeGymEnv
from experiments.train_dqn_cnn import OneConvExtractor  # needed to load CNN
from experiments.train_dqn_cnn_lstm import CNNLSTMExtractor, TemporalObservationWrapper  # needed to load CNN-LSTM


def make_env(a, temporal=False):
    env = GameOfLifeGymEnv(grid_size=a.grid_size, density=a.density,
                           max_generations=a.max_generations)
    if temporal:
        env = TemporalObservationWrapper(env, history_length=a.history_length)
    return env


def rollout(env, name, model, seed, a):
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(a.seed + 100_000 + seed)
    no_op = int(getattr(env.unwrapped, "no_op_action", env.action_space.n - 1))
    rewards, densities = [], [float(np.asarray(obs).mean())]
    done = False
    while not done and len(rewards) < a.max_generations:
        if name == "Random":
            action = env.action_space.sample()
        elif name == "No action":
            action = no_op
        else:
            action, _ = model.predict(obs, deterministic=True)
            action = int(np.asarray(action).item())
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        densities.append(float(np.asarray(obs).mean()))
        done = terminated or truncated
    return np.asarray(rewards), np.asarray(densities)


def evaluate(name, model, temporal, a):
    env = make_env(a, temporal)
    rewards = np.full((a.episodes, a.max_generations), np.nan)
    densities = np.full((a.episodes, a.max_generations + 1), np.nan)
    returns, lengths, extinct = [], [], []
    try:
        for i in range(a.episodes):
            # Same initial seed for all policies: paired comparison.
            r, d = rollout(env, name, model, a.seed + i, a)
            rewards[i, :len(r)] = r
            densities[i, :len(d)] = d
            returns.append(float(r.sum()))
            lengths.append(len(r))
            extinct.append(bool(d[-1] == 0.0))
            if (i + 1) % 10 == 0 or i == 0:
                print(f"[{name}] episodio {i+1}/{a.episodes}")
    finally:
        env.close()
    return dict(name=name, rewards=rewards, densities=densities,
                returns=np.asarray(returns), lengths=np.asarray(lengths),
                extinct=np.asarray(extinct))


def stats(x):
    with np.errstate(invalid="ignore"):
        return np.nanmean(x, axis=0), np.nanstd(x, axis=0)


def save_outputs(results, out, a):
    # Resumen por política
    with (out / "comparison_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["policy", "episodes", "mean_return", "std_return",
                    "mean_episode_length", "extinction_rate", "mean_final_density"])
        for x in results:
            final_d = [row[np.where(~np.isnan(row))[0][-1]] for row in x["densities"]]
            w.writerow([x["name"], a.episodes, x["returns"].mean(),
                        x["returns"].std(), x["lengths"].mean(),
                        x["extinct"].mean(), np.mean(final_d)])

    # Métricas medias y desviaciones por generación
    with (out / "comparison_by_generation.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["generation"]
        for x in results:
            header += [x["name"]+"_reward_mean", x["name"]+"_reward_std",
                       x["name"]+"_density_mean", x["name"]+"_density_std"]
        w.writerow(header)
        for g in range(a.max_generations):
            row = [g + 1]
            for x in results:
                rm, rs = stats(x["rewards"])
                dm, ds = stats(x["densities"])
                row += [rm[g], rs[g], dm[g+1], ds[g+1]]
            w.writerow(row)

    # Datos por episodio
    with (out / "comparison_by_episode.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["episode", "seed", "policy", "total_reward",
                    "episode_length", "extinct"])
        for x in results:
            for i in range(a.episodes):
                w.writerow([i+1, a.seed+i, x["name"], x["returns"][i],
                            x["lengths"][i], x["extinct"][i]])


def plot_outputs(results, out, a):
    xs = np.arange(1, a.max_generations + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    for x in results:
        m, s = stats(x["rewards"])
        ax.plot(xs, m, label=x["name"])
        ax.fill_between(xs, m-s, m+s, alpha=.15)
    ax.set(title=f"Recompensa por generación ({a.episodes} episodios)",
           xlabel="Generación", ylabel="Recompensa media por paso")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(out / "comparison_reward_by_generation.png", dpi=130)
    plt.close(fig)

    xs = np.arange(0, a.max_generations + 1)
    fig, ax = plt.subplots(figsize=(10, 5))
    for x in results:
        m, s = stats(x["densities"])
        ax.plot(xs, m, label=x["name"])
        ax.fill_between(xs, m-s, m+s, alpha=.15)
    ax.set(title=f"Densidad celular por generación ({a.episodes} episodios)",
           xlabel="Generación", ylabel="Fracción de células vivas", ylim=(0, 1))
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(out / "comparison_density_by_generation.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.boxplot([x["returns"] for x in results],
               tick_labels=[x["name"] for x in results], showmeans=True)
    ax.set(title="Retorno acumulado por política", ylabel="Retorno acumulado")
    ax.grid(axis="y", alpha=.3); fig.tight_layout()
    fig.savefig(out / "comparison_return_boxplot.png", dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Compara CNN-LSTM, CNN, aleatorio y sin acción.")
    p.add_argument("--cnn-model", default="results/cnn_dqn/models/best/best_model.zip")
    p.add_argument("--cnn-lstm-model", default="results/cnn_lstm_dqn/models/best/best_model.zip")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--grid-size", type=int, default=20)
    p.add_argument("--density", type=float, default=.2)
    p.add_argument("--max-generations", type=int, default=100)
    p.add_argument("--history-length", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--output", default="results/comparison_cnn_lstm")
    a = p.parse_args()
    if a.episodes < 1 or a.max_generations < 1 or a.grid_size < 3:
        p.error("episodes/max-generations deben ser positivos y grid-size >= 3")
    if not 0 <= a.density <= 1:
        p.error("density debe estar entre 0 y 1")
    for label, path in [("CNN", a.cnn_model), ("CNN-LSTM", a.cnn_lstm_model)]:
        if not Path(path).is_file():
            p.error(f"No existe el modelo {label}: {path}")

    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    print("Cargando modelos...")
    cnn = DQN.load(a.cnn_model, device=a.device)
    cnn_lstm = DQN.load(a.cnn_lstm_model, device=a.device)

    results = [
        evaluate("CNN-LSTM", cnn_lstm, True, a),
        evaluate("CNN", cnn, False, a),
        evaluate("Random", None, False, a),
        evaluate("No action", None, False, a),
    ]
    save_outputs(results, out, a)
    plot_outputs(results, out, a)

    print("\\n========== RESUMEN ==========")
    for x in results:
        print(f'{x["name"]:9s} | retorno={x["returns"].mean():.4f} +/- '
              f'{x["returns"].std():.4f} | duración={x["lengths"].mean():.2f} '
              f'| extinción={100*x["extinct"].mean():.1f}%')
    print("Resultados guardados en:", out)


if __name__ == "__main__":
    main()
