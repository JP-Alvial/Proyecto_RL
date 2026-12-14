"""Visualiza un episodio con una política elegida."""
import argparse
import numpy as np
from environments.gym_wrapper import GameOfLifeGymEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["random", "no_intervention"],
                        default="random")
    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--density", type=float, default=0.2)
    parser.add_argument("--max-generations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    env = GameOfLifeGymEnv(
        grid_size=args.grid_size,
        density=args.density,
        max_generations=args.max_generations,
        render_mode="human",
    )
    rng = np.random.default_rng(args.seed)
    obs, _ = env.reset(seed=args.seed)
    env.render()

    done = False
    while not done:
        action = (int(rng.integers(env.action_space.n))
                  if args.policy == "random" else env.no_op_action)
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    print(
        f"Fin: generación={info['generation']}, "
        f"células vivas={info['alive_cells']}, "
        f"densidad={info['density']:.3f}"
    )
    env.close()


if __name__ == "__main__":
    main()
