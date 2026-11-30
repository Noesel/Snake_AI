"""Demo selection: the best run of a method and its best games, replayed exactly."""

import json
from pathlib import Path

import numpy as np

from snake_ai.core import Action, GameConfig, Observation
from snake_ai.demo import DemoSlot, SnapshotEntry, best_run, find_run_collections
from snake_ai.runs import SnapshotMeta


class HashPolicy:
    """Deterministic, stateless and still varied: the move depends only on the input."""

    def act(self, observation: Observation) -> Action:
        return Action(int(np.abs(observation).sum() * 1000) % len(Action))


def _meta(run: str = "run") -> SnapshotMeta:
    return SnapshotMeta.describe(
        method="test",
        run=run,
        progress=0,
        unit="env_steps",
        seed=0,
        game_config=GameConfig(),
        local_awareness=False,
    )


def test_ranked_slot_replays_its_best_game(tmp_path: Path) -> None:
    meta = _meta()
    entry = SnapshotEntry(tmp_path, meta, None)
    slot = DemoSlot("test", [entry], lambda _: (HashPolicy(), meta), GameConfig(), max_steps=300)

    slot.play_ranked(range(8), 0)
    ranking = slot.ranking()
    scores = [score for _, score in ranking]
    assert scores == sorted(scores, reverse=True)
    assert sorted(game for game, _ in ranking) == list(range(1, 9))

    while not slot.done:
        slot.step()
    assert slot.state.score == ranking[0][1]


def _write_run(root: Path, name: str, mean_score: float) -> None:
    snapshot = root / "test" / name / "snapshots" / "env_steps_000000000000"
    snapshot.mkdir(parents=True)
    _meta(name).save(snapshot)
    record = {"progress": 0, "evaluation": {"mean_score": mean_score, "max_score": 1}}
    (root / "test" / name / "metrics.jsonl").write_text(json.dumps(record) + "\n")


def test_best_run_prefers_highest_mean_over_newest(tmp_path: Path) -> None:
    _write_run(tmp_path, "20261101T000000Z_old", mean_score=5.0)
    _write_run(tmp_path, "20261102T000000Z_new", mean_score=3.0)

    entries = best_run(tmp_path, "test", GameConfig())

    assert [entry.meta.run for entry in entries] == ["20261101T000000Z_old"]


def _write_budget(root: Path, method: str, name: str, train: dict[str, int]) -> None:
    run = root / method / name
    (run / "snapshots" / "s0").mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"method": method, "train": train}))


def test_run_collections_are_named_by_training_budget(tmp_path: Path) -> None:
    _write_budget(tmp_path / "runs", "ppo", "a", {"total_timesteps": 3_000_000})
    _write_budget(tmp_path / "runs", "neat", "b", {"generations": 300})
    long = tmp_path / "experiments" / "long" / "runs"
    _write_budget(long, "a2c", "c", {"total_timesteps": 10_000_000})
    # A failed start without snapshots does not count.
    (long / "neat" / "d").mkdir(parents=True)

    collections = find_run_collections(tmp_path)

    assert [(c.root, c.label, c.runs) for c in collections] == [
        (tmp_path / "runs", "3M steps / 300 generations", 2),
        (long, "10M steps", 1),
    ]
