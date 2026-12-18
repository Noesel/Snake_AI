"""Batched Snake and feed-forward NEAT evaluation with reference-compatible food RNG."""

import random

import neat
import torch

from snake_ai.core import GameConfig


class BatchedNetworks:
    """Pack feed-forward tanh/sum neat-python phenotypes with varied topologies."""

    def __init__(self, genomes, config, device):
        nets = [neat.nn.FeedForwardNetwork.create(g, config) for g in genomes]
        self.n = len(nets)
        self.inputs = len(config.genome_config.input_keys)
        self.outputs = len(config.genome_config.output_keys)
        self.depth = max((len(n.node_evals) for n in nets), default=0)
        self.weights = torch.zeros(
            (self.n, self.depth, self.inputs + self.depth), dtype=torch.float64
        )
        self.bias = torch.zeros((self.n, self.depth), dtype=torch.float64)
        self.response = torch.ones((self.n, self.depth), dtype=torch.float64)
        self.out = torch.full((self.n, self.outputs), -1, dtype=torch.long)
        for i, net in enumerate(nets):
            mapping = {key: j for j, key in enumerate(net.input_nodes)}
            for j, (node, activation, aggregation, bias, response, links) in enumerate(
                net.node_evals
            ):
                if (
                    activation.__name__ != "tanh_activation"
                    or aggregation.__name__ != "sum_aggregation"
                ):
                    raise ValueError("prototype supports only tanh activation and sum aggregation")
                self.bias[i, j] = bias
                self.response[i, j] = response
                for source, weight in links:
                    self.weights[i, j, mapping[source]] = weight
                mapping[node] = self.inputs + j
            for j, node in enumerate(net.output_nodes):
                if node in mapping:
                    self.out[i, j] = mapping[node]
        self.weights = self.weights.to(device)
        self.bias = self.bias.to(device)
        self.response = self.response.to(device)
        self.out = self.out.to(device)

    def evaluate(self, observations):
        # Shape [genomes, episodes, inputs]. Dummy output column implements
        # neat-python's zero value for outputs that have no evaluable inputs.
        values = torch.cat(
            (
                observations.to(torch.float64),
                observations.new_zeros(
                    (*observations.shape[:2], self.depth + 1), dtype=torch.float64
                ),
            ),
            dim=2,
        )
        for j in range(self.depth):
            total = (values[:, :, : self.inputs + self.depth] * self.weights[:, None, j, :]).sum(
                dim=2
            )
            value = torch.tanh(
                torch.clamp(
                    2.5 * (self.bias[:, None, j] + self.response[:, None, j] * total), -60, 60
                )
            )
            values[:, :, self.inputs + j] = value
        indices = torch.where(self.out < 0, self.inputs + self.depth, self.out)
        return values.gather(2, indices[:, None, :].expand(-1, observations.shape[1], -1))


class BatchedSnake:
    """Tensor-based games. Integer cells are row-major and body is head first."""

    def __init__(self, count, config: GameConfig, device, *, food=None):
        self.cfg, self.device, self.count = config, device, count
        self.cells = config.width * config.height
        self.body = torch.full((count, self.cells), -1, device=device, dtype=torch.long)
        start = config.height // 2 * config.width + config.width // 2
        for i in range(config.start_length):
            self.body[:, i] = start + i * config.width
        self.length = torch.full((count,), config.start_length, device=device, dtype=torch.long)
        self.direction = torch.zeros(count, device=device, dtype=torch.long)
        self.energy = torch.full((count,), config.max_energy, device=device, dtype=torch.long)
        self.score = torch.zeros(count, device=device, dtype=torch.long)
        self.steps = torch.zeros(count, device=device, dtype=torch.long)
        # 0 active, 1 wall, 2 self, 3 energy, 4 board full
        self.reason = torch.zeros(count, device=device, dtype=torch.long)
        self.food = self._random_food() if food is None else food.to(device).clone()
        self.reward = torch.zeros(count, device=device, dtype=torch.float64)

    def _occupied(self):
        occupied = torch.zeros((self.count, self.cells + 1), device=self.device, dtype=torch.long)
        occupied.scatter_add_(1, (self.body + 1), (self.body >= 0).long())
        return occupied[:, 1:] > 0

    def _random_food(self):
        free = ~self._occupied()
        count = free.sum(dim=1)
        choice = (torch.rand(self.count, device=self.device) * count.clamp(min=1)).long()
        selected = (free.long().cumsum(dim=1) == (choice + 1)[:, None]) & free
        return torch.where(count > 0, selected.long().argmax(dim=1), -1)

    def observation(self, local_awareness=True):
        cfg = self.cfg
        values = torch.zeros((self.count, self.cells + 1), device=self.device)
        ranks = (
            self.length[:, None] - torch.arange(self.cells, device=self.device)[None, :]
        ).clamp(min=0)
        values.scatter_add_(1, self.body + 1, ranks.float() / self.cells)
        grid = values[:, 1:]
        head = self.body[:, 0]
        hx, hy = head % cfg.width, head // cfg.width
        dx, dy = self.food % cfg.width - hx, self.food // cfg.width - hy
        vx = torch.tensor([0, 1, 0, -1], device=self.device)[self.direction]
        vy = torch.tensor([-1, 0, 1, 0], device=self.device)[self.direction]
        span = max(cfg.width, cfg.height)
        ahead = (dx * vx + dy * vy).float() / span / 2 + 0.5
        right = (dy * vx - dx * vy).float() / span / 2 + 0.5
        heading = torch.nn.functional.one_hot(self.direction, 4).float()
        occupied = self._occupied()
        tail = self.body.gather(1, (self.length - 1)[:, None])
        occupied.scatter_(1, tail, False)
        dangers = []
        for turn in (0, -1, 1):
            d = (self.direction + turn) % 4
            nx = hx + torch.tensor([0, 1, 0, -1], device=self.device)[d]
            ny = hy + torch.tensor([-1, 0, 1, 0], device=self.device)[d]
            outside = (nx < 0) | (nx >= cfg.width) | (ny < 0) | (ny >= cfg.height)
            idx = (ny * cfg.width + nx).clamp(0, self.cells - 1)
            dangers.append((outside | occupied.gather(1, idx[:, None]).squeeze(1)).float())
        if not local_awareness:
            return torch.cat(
                (
                    grid,
                    ahead[:, None],
                    right[:, None],
                    heading,
                    (self.energy.clamp(min=0).float() / cfg.max_energy)[:, None],
                ),
                dim=1,
            )
        return torch.cat(
            (
                grid,
                ahead[:, None],
                right[:, None],
                heading,
                (self.energy.clamp(min=0).float() / cfg.max_energy)[:, None],
                torch.stack(dangers, dim=1),
            ),
            dim=1,
        )

    def step(self, actions, *, next_food=None):
        cfg = self.cfg
        active = self.reason == 0
        self.steps += active.long()
        self.direction = torch.where(active, (self.direction + actions - 1) % 4, self.direction)
        head = self.body[:, 0]
        hx, hy = head % cfg.width, head // cfg.width
        dx = torch.tensor([0, 1, 0, -1], device=self.device)[self.direction]
        dy = torch.tensor([-1, 0, 1, 0], device=self.device)[self.direction]
        nx, ny = hx + dx, hy + dy
        wall = active & ((nx < 0) | (nx >= cfg.width) | (ny < 0) | (ny >= cfg.height))
        new = ny * cfg.width + nx
        body_index = torch.arange(self.cells, device=self.device)[None, :]
        collision = (
            active
            & ~wall
            & ((self.body == new[:, None]) & (body_index < (self.length - 1)[:, None])).any(dim=1)
        )
        moving = active & ~wall & ~collision
        ate = moving & (new == self.food)
        self.reason = torch.where(wall, 1, torch.where(collision, 2, self.reason))
        shifted = torch.cat((new[:, None], self.body[:, :-1]), dim=1)
        new_length = self.length + ate.long()
        shifted = torch.where(body_index < new_length[:, None], shifted, -1)
        self.body = torch.where(moving[:, None], shifted, self.body)
        self.length = new_length
        self.energy = torch.where(moving, self.energy - 1, self.energy)
        self.energy = torch.where(ate, cfg.max_energy, self.energy)
        self.score += ate.long()
        full = ate & (self.length == self.cells)
        energy = moving & ~ate & (self.energy <= 0)
        self.reason = torch.where(full, 4, torch.where(energy, 3, self.reason))
        generated = self._random_food() if next_food is None else next_food.to(self.device)
        self.food = torch.where(ate, generated, self.food)
        rewards = cfg.rewards
        self.reward += torch.where(
            wall | collision,
            rewards.collision,
            torch.where(
                full,
                rewards.food + rewards.board_full_bonus,
                torch.where(
                    ate,
                    rewards.food,
                    torch.where(
                        energy, rewards.energy_depleted, torch.where(moving, rewards.step, 0.0)
                    ),
                ),
            ),
        )


def _place_food(rng, body, cfg):
    occupied = set(body)
    if len(occupied) >= cfg.width * cfg.height:
        return -1
    for _ in range(64):
        x, y = rng.randrange(cfg.width), rng.randrange(cfg.height)
        cell = y * cfg.width + x
        if cell not in occupied:
            return cell
    free = [cell for cell in range(cfg.width * cfg.height) if cell not in occupied]
    return rng.choice(free)


def evaluate_genomes(genomes, neat_config, cfg, env, seeds, device="cuda"):
    """Return training games in genome order with SnakeGame-compatible RNG.

    Synchronizes after each move to place food with each game's Python RNG.
    Float64 reduces but cannot eliminate CPU/GPU action differences near ties.
    """
    n, episodes = len(genomes), len(seeds)
    device = torch.device(device)
    nets = BatchedNetworks(genomes, neat_config, device)
    generators = [random.Random(seed) for _ in genomes for seed in seeds]
    head = cfg.height // 2 * cfg.width + cfg.width // 2
    initial_body = [head + i * cfg.width for i in range(cfg.start_length)]
    initial_food = [_place_food(rng, initial_body, cfg) for rng in generators]
    games = BatchedSnake(n * episodes, cfg, device, food=torch.tensor(initial_food))
    placeholder = torch.full((n * episodes,), -1, dtype=torch.long, device=device)
    with torch.no_grad():
        while True:
            observations = games.observation(env.local_awareness).reshape(n, episodes, -1)
            actions = nets.evaluate(observations).argmax(dim=2).reshape(-1)
            previous = games.score.clone()
            games.step(actions, next_food=placeholder)
            ate_indices = (games.score > previous).nonzero().flatten().tolist()
            if ate_indices:
                rows = games.body[ate_indices].cpu().tolist()
                food = [
                    _place_food(generators[index], [x for x in row if x >= 0], cfg)
                    for index, row in zip(ate_indices, rows, strict=True)
                ]
                games.food[ate_indices] = torch.tensor(food, dtype=torch.long, device=device)
            truncated = (games.reason == 0) & (games.steps >= env.max_episode_steps)
            games.reason = torch.where(truncated, 5, games.reason)
            if not bool((games.reason == 0).any()):
                break
    scores = games.score.cpu().tolist()
    steps = games.steps.cpu().tolist()
    rewards = games.reward.cpu().tolist()
    reasons = games.reason.cpu().tolist()
    names = {1: "wall", 2: "self", 3: "energy", 4: "board_full", 5: "truncated"}
    return [
        tuple(
            (
                scores[i * episodes + j],
                steps[i * episodes + j],
                rewards[i * episodes + j],
                names[reasons[i * episodes + j]],
                seed,
            )
            for j, seed in enumerate(seeds)
        )
        for i in range(n)
    ]
