"""Visualiza un episodio con una política elegida."""
import argparse
import numpy as np
import matplotlib.pyplot as plt                                        
from environments.gym_wrapper import GameOfLifeGymEnv
from experiments.ppo import PPOAgent                                   


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", choices=["random", "no_intervention", "ppo"],   
                        default="random")
    parser.add_argument("--model", type=str,                           
                        default="results/ppo/models/best/best_model.pt")
    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--density", type=float, default=0.2)
    parser.add_argument("--max-generations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    agent = None                                                       
    if args.policy == "ppo":                                           
        agent = PPOAgent.load(args.model, device="auto")               
        args.grid_size = agent.cfg.grid_size                           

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
    interventions = 0                                                  
    while not done:
        if args.policy == "random":
            action = int(rng.integers(env.action_space.n))
        elif args.policy == "ppo":                                     
            action = agent.predict(obs)                                
        else:
            action = env.no_op_action
        interventions += int(action != env.no_op_action)              
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    print(
        f"Fin: generación={info['generation']}, "
        f"células vivas={info['alive_cells']}, "
        f"densidad={info['density']:.3f}, "
        f"intervenciones={interventions}"                              
    )

    plt.ioff()                                                         
    plt.show()                  
    env.close()


if __name__ == "__main__":
    main()