"""Separate 100-game test of each run's best snapshot, as done for dense-comparison.

Selection rule (matches the existing ``test-evaluation.json`` files of the 3M/300-generation
runs): among the *saved* snapshots, take the one with the highest 20-game evaluation mean
from ``metrics.jsonl`` (ties: later snapshot). Then play 100 games with test seed 9876543
and at most 10000 steps, and write ``test-evaluation.json`` next to ``metrics.jsonl``.

Usage (from the Snake_AI directory):
    .venv/bin/python experiments/long-comparison/test_evaluation.py [runs-dir] [--force]
"""

import json
import sys
from pathlib import Path

from snake_ai.cli import CONFIGS, _load_policy
from snake_ai.core import GameConfig
from snake_ai.demo import load_run, start_index
from snake_ai.evaluation import evaluate
from snake_ai.settings import EnvSettings, EvaluationSettings

TEST = EvaluationSettings(episodes=100, seed=9876543, max_steps=10000)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    force = "--force" in sys.argv
    root = Path(args[0]) if args else Path(__file__).parent / "runs"
    game_config = GameConfig.load(CONFIGS / "game.toml")
    for run in sorted(root.glob("*/*/")):
        out = run / "test-evaluation.json"
        entries = load_run(run, game_config)
        if not entries:
            print(f"skip {run} (no compatible snapshots)")
            continue
        if out.exists() and not force:
            print(f"keep {out}")
            continue
        entry = entries[start_index(entries, "best")]
        policy, meta = _load_policy(entry.path, game_config)
        env = EnvSettings(local_awareness=meta.local_awareness, max_episode_steps=TEST.max_steps)
        summary = evaluate(policy, game_config, env, TEST)
        record = {
            "progress": meta.progress,
            "unit": meta.unit,
            "settings": {"episodes": TEST.episodes, "seed": TEST.seed, "max_steps": TEST.max_steps},
            "summary": summary.to_dict(),
            "games": [
                {"seed": g.seed, "score": g.score, "steps": g.steps, "end_reason": g.end_reason}
                for g in summary.episodes
            ],
        }
        out.write_text(json.dumps(record, indent=2) + "\n")
        s = record["summary"]
        print(
            f"{run.parent.name:9} {run.name}  snapshot {meta.progress:>9} {meta.unit:11} "
            f"eval20 {entry.mean_score:5.2f}  "
            f"test100 mean {s['mean_score']:5.2f} max {s['max_score']}"
        )


if __name__ == "__main__":
    main()
