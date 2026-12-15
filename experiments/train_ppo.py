from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                                   
import matplotlib.pyplot as plt                         
import numpy as np

from environments.gym_wrapper import GameOfLifeGymEnv
from experiments.ppo import PPOAgent, PPOConfig

WINDOW = 20                                             # ventana de la media móvil (en episodios)


def build_env(args):
    return GameOfLifeGymEnv(
        grid_size=args.grid_size,
        density=args.density,
        max_generations=args.max_generations,
    )


class VecEnv:
    #Varios entornos en serie con reinicio automático.

    def __init__(self, args, n_envs):
        self.envs = [build_env(args) for _ in range(n_envs)]
        self.n_envs = n_envs
        self.base_seed = args.seed

    def reset(self):
        # Una semilla distinta por entorno
        obs = []
        for i, env in enumerate(self.envs):
            reset_obs, _ = env.reset(seed=self.base_seed + i)
            obs.append(reset_obs)
        return np.stack(obs)

    # Avanza un paso en todos los entornos en paralelo,devuelve los resultados vectorizados.
    def step(self, actions):
        obs_l, final_l = [], []
        rew = np.zeros(self.n_envs, dtype=np.float32)
        term = np.zeros(self.n_envs, dtype=bool)
        trunc = np.zeros(self.n_envs, dtype=bool)
        for i, (env, action) in enumerate(zip(self.envs, actions)):
            obs, r, te, tr, _ = env.step(int(action))
            final_l.append(obs)                      # observación antes del auto-reset
            rew[i], term[i], trunc[i] = r, te, tr
            if te or tr:
                obs, _ = env.reset()
            obs_l.append(obs)
        return np.stack(obs_l), rew, term, trunc, np.stack(final_l)

    def close(self):
        for env in self.envs:
            env.close()

# Retorno por episodio con semillas fijas
def evaluate(agent, env, n_episodes, seed):
    returns = []

    for i in range(n_episodes):
        # Semilla reproducible distinta para cada episodio de evaluación
        obs, _ = env.reset(seed=seed + i)
        total, done = 0.0, False

        while not done:
            # Obtiene la acción del agente y avanza un paso en el entorno
            obs, r, terminated, truncated, _ = env.step(agent.predict(obs))
            total += float(r)
            done = terminated or truncated

        # Guarda el retorno acumulado del episodio completo
        returns.append(total)

    # Devuelve el retorno de cada episodio
    return np.asarray(returns)


# Dibuja las curvas del entrenamiento en una sola figura.
def plot_training(history, output_dir):

    # Figura 1: retorno de cada episodio de entrenamiento 
    fig, ax = plt.subplots(figsize=(10, 5))
    returns = np.asarray(history["episode_returns"])
    if len(returns):
        x = np.arange(1, len(returns) + 1)
        ax.plot(x, returns, alpha=0.3, label="Retorno por episodio")
        if len(returns) >= WINDOW:
            ma = np.convolve(returns, np.ones(WINDOW) / WINDOW, mode="valid")
            ax.plot(x[WINDOW - 1:], ma, linewidth=2, label=f"Media móvil ({WINDOW})")
        ax.legend()
    ax.set(title="PPO: retorno por episodio (entrenamiento)",
           xlabel="Episodio", ylabel="Retorno acumulado")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = output_dir / "ppo_reward_vs_episode.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Gráfica:", path)

    # Figura 2: evaluación periódica 
    fig, ax = plt.subplots(figsize=(10, 5))
    if history["eval_t"]:
        t = np.asarray(history["eval_t"])
        m = np.asarray(history["eval_mean"])
        s = np.asarray(history["eval_std"])
        ax.plot(t, m, marker="o", label="Retorno medio de evaluación")
        ax.fill_between(t, m - s, m + s, alpha=0.2)      
        ax.legend()
    ax.set(title="PPO: evaluación durante el entrenamiento",
           xlabel="Timesteps", ylabel="Retorno medio")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = output_dir / "ppo_evaluation_vs_timesteps.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Gráfica:", path)

    # Figura 3: entropía de la política en cada actualización.

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(history["upd_t"], history["entropy"])
    ax.set(title="PPO: entropía de la política",
           xlabel="Timesteps", ylabel="Entropía")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = output_dir / "ppo_entropy.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Gráfica:", path)

def train(agent, args, models_dir):
    c = agent.cfg
    vec = VecEnv(args, c.n_envs)
    eval_env = build_env(args)
    obs = vec.reset()
    buf = agent.new_buffer()

    batch = c.n_envs * c.n_steps                       # timesteps por actualización
    n_updates = int(np.ceil(args.total_timesteps / batch))
    ep_ret = np.zeros(c.n_envs)                        # retorno del episodio en curso
    recent_returns = []
    timesteps, next_eval, best_mean = 0, args.eval_freq, -np.inf
    t0 = time.time()

    # <-- GRÁFICO: registro de lo que se grafica al final
    history = {"episode_returns": [],                   # retorno de cada episodio terminado
               "eval_t": [], "eval_mean": [], "eval_std": [],   # evaluaciones periódicas
               "upd_t": [], "entropy": []}              # entropía por actualización

    try:
        for update in range(1, n_updates + 1):
            # Decaimiento lineal del learning rate
            if c.anneal_lr:
                agent.set_lr_fraction(1.0 - (update - 1) / n_updates)

            # ---------- 1) Recolección de experiencia ----------
            buf.reset()
            while not buf.full:
                actions, logp, values = agent.act(obs)
                next_obs, rew, term, trunc, final_obs = vec.step(actions.cpu().numpy())
                timesteps += c.n_envs
                ep_ret += rew

                # Truncamiento por tiempo
                shaped = rew.copy()
                if trunc.any():
                    idx = np.where(trunc)[0]
                    shaped[idx] += c.gamma * agent.value(final_obs[idx]).cpu().numpy()

                done = term | trunc
                buf.add(obs, actions, logp, shaped, done, values)
                obs = next_obs

                for i in np.where(done)[0]:
                    recent_returns.append(float(ep_ret[i]))
                    history["episode_returns"].append(float(ep_ret[i]))   # <-- GRÁFICO
                    ep_ret[i] = 0.0

            # GAE y actualización PPO
            buf.compute_gae(agent.value(obs))
            stats = agent.update(buf)
            history["upd_t"].append(timesteps)                            # <-- GRÁFICO
            history["entropy"].append(stats["entropy"])                   # <-- GRÁFICO

            # Evaluación periódica y  mejor modelo
            if timesteps >= next_eval:
                res = evaluate(agent, eval_env, args.eval_episodes, args.seed + 10_000)
                history["eval_t"].append(timesteps)                       # <-- GRÁFICO
                history["eval_mean"].append(float(res.mean()))            # <-- GRÁFICO
                history["eval_std"].append(float(res.std()))              # <-- GRÁFICO
                if res.mean() > best_mean:             # solo se guarda si mejora
                    best_mean = float(res.mean())
                    agent.save(models_dir / "best" / "best_model.pt")
                print(f"  [eval] t={timesteps:,} | retorno={res.mean():.3f} "
                      f"± {res.std():.3f} | mejor={best_mean:.3f}")
                next_eval += args.eval_freq

            if update % 10 == 0 or update == n_updates:
                last = recent_returns[-20:]
                print(f"update {update}/{n_updates} | t={timesteps:,} | "
                      f"ret(20ep)={np.mean(last) if last else float('nan'):.3f} | "
                      f"entropía={stats['entropy']:.3f} | kl={stats['approx_kl']:.4f} | "
                      f"v_loss={stats['v_loss']:.4f} | "
                      f"{timesteps / (time.time() - t0):.0f} steps/s")
    finally:
        vec.close()
        eval_env.close()
    return history                                                        # <-- GRÁFICO


def main():
    p = argparse.ArgumentParser(description="Entrenamiento PPO propio en Game of Life.")
    # Experimento (los hiperparámetros de PPO se definen en PPOConfig, en ppo.py)
    p.add_argument("--policy", choices=["mlp", "cnn"], default="mlp")
    p.add_argument("--total-timesteps", type=int, default=500_000)
    p.add_argument("--grid-size", type=int, default=10)
    p.add_argument("--density", type=float, default=.2)
    p.add_argument("--max-generations", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")

    # Evaluación durante el entrenamiento (para elegir el mejor modelo)
    p.add_argument("--eval-freq", type=int, default=10_000, help="En timesteps totales")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--output", default="results/ppo")
    a = p.parse_args()

    if a.total_timesteps <= 0 or a.grid_size < 3:
        p.error("total-timesteps debe ser positivo y grid-size >= 3")
    if not 0.0 <= a.density <= 1.0:
        p.error("density debe estar entre 0 y 1")
    if a.eval_freq <= 0 or a.eval_episodes <= 0:
        p.error("eval-freq y eval-episodes deben ser positivos")

    output_dir = Path(a.output)                                           # <-- GRÁFICO
    models = output_dir / "models"
    (models / "best").mkdir(parents=True, exist_ok=True)

    # Solo se pasa lo que depende del experimento; el resto usa los valores de PPOConfig.
    cfg = PPOConfig(grid_size=a.grid_size, arch=a.policy, seed=a.seed, device=a.device)
    agent = PPOAgent(cfg)
    print(f"Arquitectura={a.policy}; acciones={cfg.n_actions}")
    print(f"Entrenando {a.total_timesteps:,} timesteps en {agent.device} "
          f"({cfg.n_envs} entornos)")

    history = train(agent, a, models)                                     # <-- GRÁFICO

    agent.save(models / "ppo_final.pt")
    plot_training(history, output_dir)                                    # <-- GRÁFICO
    print("Modelo final:", models / "ppo_final.pt")
    print("Mejor modelo:", models / "best" / "best_model.pt")


if __name__ == "__main__":
    main()