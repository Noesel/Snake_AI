import json

from snake_ai.dashboard import load_runs, load_training


def test_discovery_deduplicates_roots_and_reports_invalid_lines(tmp_path):
    run = tmp_path / "ppo" / "run1"
    run.mkdir(parents=True)
    (run / "config.json").write_text(
        json.dumps({"method": "ppo", "env": {"local_awareness": True}})
    )
    (run / "metrics.jsonl").write_text('{"progress": 10, "evaluation": {"mean_score": 2}}\n{\n')

    result = load_runs([tmp_path, run])

    assert len(result["runs"]) == 1
    assert result["runs"][0]["records"][0]["evaluation"]["mean_score"] == 2
    assert result["runs"][0]["config"]["env"]["local_awareness"] is True
    assert any("line 2" in warning for warning in result["warnings"])


def test_missing_root_is_reported(tmp_path):
    result = load_runs([tmp_path / "missing"])
    assert result["runs"] == []
    assert result["warnings"]


def test_training_aggregation_preserves_raw_values(tmp_path):
    rows = [
        {"progress": i, "unit": "env_steps", "score": i, "steps": i + 1, "reward": i * 2}
        for i in range(1, 4)
    ]
    (tmp_path / "training.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    raw, count = load_training(tmp_path, 1)
    grouped, _ = load_training(tmp_path, 2)
    assert count == 3
    assert [point["training"]["score"] for point in raw] == [1, 2, 3]
    assert grouped[0]["training"]["score"] == 1.5
    assert grouped[0]["games"] == 2
    assert grouped[1]["games"] == 1


def test_training_pages_do_not_drop_or_repeat_games(tmp_path):
    rows = [{"progress": i, "unit": "env_steps", "score": i} for i in range(5)]
    (tmp_path / "training.jsonl").write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    first, count = load_training(tmp_path, 1, offset=0, limit=2)
    second, _ = load_training(tmp_path, 1, offset=2, limit=2)
    assert count == 5
    assert [point["training"]["score"] for point in first + second] == [0, 1, 2, 3]
    assert [point["game_index"] for point in second] == [3, 4]


def test_worker_games_are_merged_in_step_order(tmp_path):
    first = [
        {"progress": 1, "unit": "env_steps", "score": 1, "end_reason": "self"},
        {"progress": 3, "unit": "env_steps", "score": 3, "end_reason": "wall"},
    ]
    second = [{"progress": 2, "unit": "env_steps", "score": 2, "end_reason": "self"}]
    for number, games in enumerate((first, second)):
        (tmp_path / f"training-worker-{number}.jsonl").write_text(
            "\n".join(json.dumps(game) for game in games) + "\n"
        )
    points, total = load_training(tmp_path, 2)
    assert total == 3
    assert points[0]["progress"] == 2
    assert points[0]["training"]["score"] == 1.5
    assert points[0]["training"]["self_rate"] == 100
    assert points[1]["training"]["wall_rate"] == 100


def test_evaluation_games_match_their_measurement(tmp_path):
    run = tmp_path / "a2c" / "run1"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"method": "a2c"}))
    measurements = [
        {"progress": 10, "evaluation": {"episodes": 1}},
        {"progress": 10, "evaluation": {"episodes": 1}},
    ]
    games = [{"progress": 10, "score": 2}, {"progress": 10, "score": 7}]
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(x) for x in measurements) + "\n")
    (run / "evaluation-games.jsonl").write_text("\n".join(json.dumps(x) for x in games) + "\n")
    records = load_runs([tmp_path])["runs"][0]["records"]
    assert records[0]["evaluation_games"][0]["score"] == 2
    assert records[1]["evaluation_games"][0]["score"] == 7


def test_loads_independent_test_result(tmp_path):
    run = tmp_path / "a2c" / "run1"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"method": "a2c"}))
    (run / "metrics.jsonl").write_text(json.dumps({"progress": 10}) + "\n")
    (run / "test-evaluation.json").write_text(
        json.dumps({"progress": 10, "summary": {"mean_score": 5.5}})
    )
    assert load_runs([tmp_path])["runs"][0]["test"]["summary"]["mean_score"] == 5.5
