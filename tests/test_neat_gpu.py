"""Compare the batched evaluator against the reference game on identical seeds."""

import random
from pathlib import Path

import neat
import pytest
import torch

from snake_ai.core import GameConfig
from snake_ai.settings import EnvSettings
from snake_ai.trainers.gpu_neat import evaluate_genomes
from snake_ai.trainers.neat_trainer import load_neat_config, play_genome


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("max_steps", [8, 150])
@pytest.mark.parametrize("local_awareness", [True, False])
def test_same_genomes_and_seeds(device, max_steps, local_awareness):
    random.seed(123)
    variant = "mit" if local_awareness else "ohne"
    config = load_neat_config(Path(f"experiments/dense-comparison/configs/neat-{variant}.ini"))
    population = neat.Population(config, seed=123)
    genomes = list(population.population.values())[:8]
    for i, genome in enumerate(genomes):
        for _ in range(i):
            genome.mutate(config.genome_config)
    game_config = GameConfig(max_energy=20)
    env = EnvSettings(local_awareness=local_awareness, max_episode_steps=max_steps)
    seeds = (7, 83, 12345)
    expected = [play_genome(g, config, game_config, env, seeds).games for g in genomes]
    actual = evaluate_genomes(genomes, config, game_config, env, seeds, device)
    assert actual == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_training_matches_cpu_training(tmp_path):
    import json
    import re
    import subprocess
    import sys

    source = Path("experiments/dense-comparison/configs/neat-mit.ini").read_text()
    ini = tmp_path / "neat.ini"
    ini.write_text(re.sub(r"(?m)^pop_size\s*=.*$", "pop_size = 16", source))
    result = []
    for backend in ("cpu", "cuda"):
        config_file = tmp_path / f"{backend}.toml"
        config_file.write_text(
            f"[env]\nlocal_awareness = true\nmax_episode_steps = 100\n"
            f'[train]\nneat_config = "{ini}"\ngenerations = 2\nepisodes = 3\n'
            f'seed = 13\nsnapshot_every = 1\nworkers = 2\nbackend = "{backend}"\n'
        )
        runs = tmp_path / backend
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from snake_ai.cli import main; main()",
                "train",
                "neat",
                "--config",
                str(config_file),
                "--runs",
                str(runs),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        path = next(runs.glob("neat/*/training.jsonl"))
        result.append([json.loads(line) for line in path.read_text().splitlines()])
    assert result[0] == result[1]
