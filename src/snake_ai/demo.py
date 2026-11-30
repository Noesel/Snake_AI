"""Demo model: several methods play the same games side by side.

Each slot shows one method and can switch between the snapshots of one run.
All slots play the same game seed, taken from the fixed evaluation seeds, so
what is on screen matches the evaluation numbers. In ranked mode each slot
instead plays its own evaluation games, best score first (a highlight reel,
not a fair comparison). No pygame here; the window and key handling live in
the CLI.
"""

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from snake_ai.core import GameConfig, GameState, ObservationEncoder, SnakeGame
from snake_ai.evaluation import play_episode
from snake_ai.policies import Policy
from snake_ai.runs import SnapshotMeta

logger = logging.getLogger(__name__)

type PolicyLoader = Callable[[Path], tuple[Policy, SnapshotMeta]]
type StartAt = Literal["first", "last", "best"]


@dataclass(frozen=True, slots=True)
class SnapshotEntry:
    path: Path
    meta: SnapshotMeta
    evaluation: dict[str, Any] | None
    """The evaluation record from ``metrics.jsonl``, if present."""

    @property
    def mean_score(self) -> float | None:
        return None if self.evaluation is None else self.evaluation["mean_score"]


def load_run(run: Path, game_config: GameConfig) -> list[SnapshotEntry]:
    """Compatible snapshots of one run, ordered by progress."""
    evaluations = _evaluations(run / "metrics.jsonl")
    entries = []
    for directory in sorted((run / "snapshots").glob("*/")):
        meta = SnapshotMeta.load(directory)
        try:
            meta.check_compatible(game_config)
        except ValueError as error:
            # All snapshots of a run share one layout, so one mismatch rules it out.
            logger.warning("skipping run %s: %s", run, error)
            return []
        entries.append(SnapshotEntry(directory, meta, evaluations.get(meta.progress)))
    return sorted(entries, key=lambda entry: entry.meta.progress)


def latest_run(root: Path, method: str, game_config: GameConfig) -> list[SnapshotEntry]:
    """Snapshots of the newest run of ``method`` that fits the game; may be empty."""
    # Run directory names start with a UTC timestamp, so name order is time order.
    for run in sorted((root / method).glob("*/"), reverse=True):
        entries = load_run(run, game_config)
        if entries:
            return entries
    return []


def best_run(root: Path, method: str, game_config: GameConfig) -> list[SnapshotEntry]:
    """Snapshots of the run holding the method's highest evaluation mean; may be empty.

    Falls back to the newest compatible run when no snapshot has an evaluation.
    """
    best: tuple[float, list[SnapshotEntry]] | None = None
    # Oldest first, so ties go to the newer run.
    for run in sorted((root / method).glob("*/")):
        entries = load_run(run, game_config)
        scores = [entry.mean_score for entry in entries if entry.mean_score is not None]
        if scores and (best is None or max(scores) >= best[0]):
            best = max(scores), entries
    return best[1] if best is not None else latest_run(root, method, game_config)


@dataclass(frozen=True, slots=True)
class RunCollection:
    """A directory of runs (``<root>/<method>/<run>``), named by its training budgets."""

    root: Path
    budgets: tuple[str, ...]
    runs: int

    @property
    def label(self) -> str:
        return " / ".join(self.budgets) or "unknown budget"


def find_run_collections(base: Path) -> list[RunCollection]:
    """``runs/`` and ``experiments/*/runs/`` below ``base`` that hold trained runs."""
    candidates = [base / "runs", *sorted(base.glob("experiments/*/runs"))]
    collections = []
    for root in candidates:
        # Runs without snapshots (e.g. a failed start) cannot be shown.
        runs = [run for run in sorted(root.glob("*/*/")) if any(run.glob("snapshots/*/"))]
        if runs:
            budgets = {_budget(run) for run in runs} - {None}
            ordered = sorted(budgets, key=lambda b: (b[1] != "steps", b[0]))
            labels = tuple(_format_budget(*budget) for budget in ordered)
            collections.append(RunCollection(root, labels, len(runs)))
    return collections


def _budget(run: Path) -> tuple[int, str] | None:
    """Planned training budget from the run's stored config."""
    try:
        train = json.loads((run / "config.json").read_text()).get("train", {})
    except OSError, json.JSONDecodeError:
        return None
    if "total_timesteps" in train:
        return int(train["total_timesteps"]), "steps"
    if "generations" in train:
        return int(train["generations"]), "generations"
    return None


def _format_budget(amount: int, unit: str) -> str:
    if amount >= 1_000_000 and amount % 100_000 == 0:
        return f"{amount / 1_000_000:g}M {unit}"
    return f"{amount} {unit}"


def start_index(entries: Sequence[SnapshotEntry], start: StartAt) -> int:
    if start == "first" or not entries:
        return 0
    if start == "last":
        return len(entries) - 1
    scored = [i for i, entry in enumerate(entries) if entry.mean_score is not None]
    if not scored:
        return len(entries) - 1
    # Ties go to the later snapshot.
    return max(scored, key=lambda i: (entries[i].mean_score, i))


def format_progress(meta: SnapshotMeta) -> str:
    if meta.unit == "generations":
        return f"gen {meta.progress}"
    if meta.progress >= 1_000_000:
        return f"{meta.progress / 1_000_000:.1f}M steps"
    if meta.progress >= 1_000:
        return f"{meta.progress / 1_000:.0f}k steps"
    return f"{meta.progress} steps"


class DemoSlot:
    """One method's board: a game plus the snapshot that currently plays it."""

    def __init__(
        self,
        method: str,
        entries: Sequence[SnapshotEntry],
        load: PolicyLoader,
        game_config: GameConfig,
        max_steps: int,
        index: int = 0,
    ) -> None:
        self.method = method
        self._entries = tuple(entries)
        self._load = load
        self._config = game_config
        self._max_steps = max_steps
        self._index = min(max(index, 0), max(len(self._entries) - 1, 0))
        self._game = SnakeGame(game_config)
        self._policies: dict[Path, tuple[Policy, ObservationEncoder]] = {}
        self._seed = 0
        # Ranked mode: evaluation seeds, current rank and per-snapshot rankings
        # as (game number, score), best first.
        self._ranked_seeds: tuple[int, ...] = ()
        self._rank = 0
        self._rankings: dict[Path, tuple[tuple[int, int], ...]] = {}
        self._game.reset(self._seed)

    @property
    def entry(self) -> SnapshotEntry | None:
        return self._entries[self._index] if self._entries else None

    @property
    def state(self) -> GameState:
        return self._game.state

    @property
    def done(self) -> bool:
        state = self._game.state
        return self.entry is None or state.done or state.steps >= self._max_steps

    def restart(self, seed: int) -> None:
        self._seed = seed
        self._game.reset(seed)

    def play_ranked(self, seeds: Sequence[int], rank: int) -> None:
        """Play this snapshot's ``rank``-th best game (0 = best) among ``seeds``."""
        self._ranked_seeds = tuple(seeds)
        self._rank = rank
        ranking = self.ranking()
        if ranking:
            game, _ = ranking[rank % len(ranking)]
            self.restart(self._ranked_seeds[game - 1])

    def ranking(self) -> tuple[tuple[int, int], ...]:
        """(game number, score) of the current snapshot on the ranked seeds, best first."""
        entry = self.entry
        if entry is None or not self._ranked_seeds:
            return ()
        if entry.path not in self._rankings:
            policy, encoder = self._policy(entry)
            game = SnakeGame(self._config)
            scores = [
                play_episode(policy, game, encoder, seed, self._max_steps).score
                for seed in self._ranked_seeds
            ]
            # Ties keep the evaluation order.
            order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
            self._rankings[entry.path] = tuple((i + 1, scores[i]) for i in order)
        return self._rankings[entry.path]

    def select(self, delta: int) -> None:
        """Move to an earlier or later snapshot and replay the current game."""
        index = min(max(self._index + delta, 0), max(len(self._entries) - 1, 0))
        if index != self._index:
            self._index = index
            if self._ranked_seeds:
                self.play_ranked(self._ranked_seeds, self._rank)
            else:
                self.restart(self._seed)

    def step(self) -> None:
        entry = self.entry
        if entry is None or self.done:
            return
        policy, encoder = self._policy(entry)
        self._game.step(policy.act(encoder.encode(self._game.state)))

    def title(self) -> str:
        entry = self.entry
        if entry is None:
            return self.method.upper()
        title = f"{self.method.upper()}  {format_progress(entry.meta)}"
        ranking = self.ranking()
        if ranking:
            game, _ = ranking[self._rank % len(ranking)]
            title += f"  game {game}/{len(ranking)}"
        return title

    def subtitle(self) -> str:
        entry = self.entry
        if entry is None:
            return "no compatible snapshot"
        position = f"[{self._index + 1}/{len(self._entries)}]"
        if entry.evaluation is None:
            return f"eval n/a  {position}"
        return (
            f"eval mean {entry.evaluation['mean_score']:.1f} "
            f"max {entry.evaluation['max_score']}  {position}"
        )

    def _policy(self, entry: SnapshotEntry) -> tuple[Policy, ObservationEncoder]:
        if entry.path not in self._policies:
            policy, meta = self._load(entry.path)
            encoder = ObservationEncoder(self._config, local_awareness=meta.local_awareness)
            self._policies[entry.path] = policy, encoder
        return self._policies[entry.path]


class Demo:
    """All slots on the same game; the game index walks the evaluation seeds."""

    def __init__(
        self, slots: Sequence[DemoSlot], seeds: Sequence[int], game: int = 0, ranked: bool = False
    ) -> None:
        if not slots or not seeds:
            raise ValueError("demo needs at least one slot and one seed")
        self.slots = tuple(slots)
        self._seeds = tuple(seeds)
        # Ranked: each slot plays its own games, best score first; the game index is the rank.
        self._ranked = ranked
        self._game = game % len(self._seeds)
        self.selected = 0
        self.restart()

    @property
    def all_done(self) -> bool:
        return all(slot.done for slot in self.slots)

    def game_label(self) -> str:
        if self._ranked:
            return f"Best games: rank {self._game + 1}/{len(self._seeds)} per board"
        return f"Game {self._game + 1}/{len(self._seeds)}"

    def restart(self) -> None:
        for slot in self.slots:
            if self._ranked:
                slot.play_ranked(self._seeds, self._game)
            else:
                slot.restart(self._seeds[self._game])

    def change_game(self, delta: int) -> None:
        self._game = (self._game + delta) % len(self._seeds)
        self.restart()

    def step(self) -> None:
        for slot in self.slots:
            slot.step()

    def select_slot(self, index: int) -> None:
        if 0 <= index < len(self.slots):
            self.selected = index

    def cycle_slot(self, delta: int) -> None:
        self.selected = (self.selected + delta) % len(self.slots)

    def change_snapshot(self, delta: int) -> None:
        self.slots[self.selected].select(delta)


def _evaluations(path: Path) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    records = (json.loads(line) for line in path.read_text().splitlines() if line.strip())
    return {
        record["progress"]: record["evaluation"] for record in records if "evaluation" in record
    }
