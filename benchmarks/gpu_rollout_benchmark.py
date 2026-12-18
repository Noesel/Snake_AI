"""Time experimental GPU rollouts for a fresh NEAT population, not training."""

import argparse
import json
import time
from pathlib import Path

import neat
import torch

from snake_ai.core import GameConfig
from snake_ai.trainers.gpu_neat import BatchedNetworks, BatchedSnake
from snake_ai.trainers.neat_trainer import load_neat_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=int, default=256)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if min(args.population, args.episodes, args.max_steps) < 1:
        parser.error("sizes must be positive")
    torch.manual_seed(0)
    config = load_neat_config(Path("experiments/dense-comparison/configs/neat-mit.ini"))
    config.pop_size = args.population
    population = neat.Population(config, seed=0)
    genomes = list(population.population.values())
    device = torch.device(args.device)
    start = time.perf_counter()
    networks = BatchedNetworks(genomes, config, device)
    games = BatchedSnake(args.population * args.episodes, GameConfig(), device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    setup = time.perf_counter() - start
    start = time.perf_counter()
    with torch.no_grad():
        for _tick in range(args.max_steps):
            obs = games.observation().reshape(args.population, args.episodes, -1)
            action = networks.evaluate(obs).argmax(dim=2).reshape(-1)
            games.step(action)
            if not bool((games.reason == 0).any()):
                break
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    print(
        json.dumps(
            {
                "device": str(device),
                "population": args.population,
                "episodes": args.episodes,
                "setup_seconds": round(setup, 3),
                "rollout_seconds": round(elapsed, 3),
                "ticks": _tick + 1,
                "environment_steps": int(games.steps.sum().item()),
                "unfinished": int((games.reason == 0).sum().item()),
                "mean_fitness": float(games.reward.mean().item()),
            }
        )
    )


if __name__ == "__main__":
    main()
