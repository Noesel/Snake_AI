"""Reference checks for the experimental batched evaluator (also runnable on CPU)."""

import random
from pathlib import Path

import neat
import numpy as np
import pytest
import torch

from snake_ai.core import Action, GameConfig, ObservationEncoder, SnakeGame
from snake_ai.trainers.gpu_neat import BatchedNetworks, BatchedSnake
from snake_ai.trainers.neat_trainer import load_neat_config


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_game_matches_reference(device):
    config = GameConfig(max_energy=12)
    encoder = ObservationEncoder(config, local_awareness=True)
    for seed in range(30):
        rng = random.Random(seed)
        game = SnakeGame(config)
        state = game.reset(seed)
        cell = state.food[1] * config.width + state.food[0]
        batch = BatchedSnake(1, config, device, food=torch.tensor([cell]))
        total_reward = 0
        for _ in range(150):
            np.testing.assert_allclose(
                batch.observation().cpu().numpy()[0], encoder.encode(state), atol=1e-7
            )
            action = Action(rng.randrange(3))
            result = game.step(action)
            state = game.state
            food = -1 if state.food is None else state.food[1] * config.width + state.food[0]
            batch.step(torch.tensor([int(action)], device=device), next_food=torch.tensor([food]))
            assert batch.score.item() == state.score
            assert batch.energy.item() == state.energy
            assert batch.steps.item() == state.steps
            assert batch.direction.item() == state.direction
            total_reward += result.reward
            assert batch.reward.item() == total_reward
            assert batch.body[0, : len(state.body)].cpu().tolist() == [
                y * config.width + x for x, y in state.body
            ]
            assert (
                batch.reason.item()
                == {None: 0, "wall": 1, "self": 2, "energy": 3, "board_full": 4}[
                    state.end_reason.value if state.end_reason else None
                ]
            )
            if state.done:
                break


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_network_matches_evolved_reference(device):
    random.seed(42)
    config = load_neat_config(Path("experiments/dense-comparison/configs/neat-mit.ini"))
    pop = neat.Population(config, seed=42)
    genomes = list(pop.population.values())[:12]
    for i, genome in enumerate(genomes):
        for _ in range(i):
            genome.mutate(config.genome_config)
    rng = np.random.default_rng(42)
    obs = rng.random((len(genomes), 7, 110), dtype=np.float32)
    result = (
        BatchedNetworks(genomes, config, device)
        .evaluate(torch.tensor(obs, device=device))
        .cpu()
        .numpy()
    )
    for i, genome in enumerate(genomes):
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        expected = np.array([net.activate(row.tolist()) for row in obs[i]])
        np.testing.assert_allclose(result[i], expected, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize(
    "body,direction,food,energy,action,size",
    [
        ([(5, 5), (5, 6), (5, 7)], 0, (5, 4), 1, 1, 10),
        ([(5, 5), (5, 6), (5, 7)], 0, (0, 9), 1, 1, 10),
        ([(2, 2), (3, 2), (3, 1), (2, 1)], 3, (9, 9), 10, 2, 10),
        ([(2, 2), (3, 2), (3, 1), (2, 1), (1, 1)], 3, (9, 9), 10, 2, 10),
        ([(0, 0), (0, 1), (1, 1)], 0, (1, 0), 1, 2, 2),
    ],
)
def test_targeted_rules(device, body, direction, food, energy, action, size):
    from snake_ai.core import Direction, GameState

    cfg = GameConfig(width=size, height=size, start_length=1)
    game = SnakeGame(cfg)
    state = GameState(size, size, tuple(body), food, Direction(direction), energy, 0, 0, None)
    game.reset_to(state, seed=0)
    batch = BatchedSnake(1, cfg, device, food=torch.tensor([food[1] * size + food[0]]))
    batch.body.fill_(-1)
    batch.body[0, : len(body)] = torch.tensor([y * size + x for x, y in body], device=device)
    batch.length[0] = len(body)
    batch.direction[0] = direction
    batch.energy[0] = energy
    np.testing.assert_allclose(
        batch.observation().cpu()[0],
        ObservationEncoder(cfg, local_awareness=True).encode(state),
        atol=1e-7,
    )
    result = game.step(Action(action))
    state = game.state
    new_food = -1 if state.food is None else state.food[1] * size + state.food[0]
    batch.step(torch.tensor([action], device=device), next_food=torch.tensor([new_food]))
    assert batch.reward.item() == result.reward
    assert batch.energy.item() == state.energy
    assert batch.score.item() == state.score
    assert batch.body[0, : len(state.body)].cpu().tolist() == [y * size + x for x, y in state.body]
    assert (
        batch.reason.item()
        == {None: 0, "wall": 1, "self": 2, "energy": 3, "board_full": 4}[
            state.end_reason.value if state.end_reason else None
        ]
    )
