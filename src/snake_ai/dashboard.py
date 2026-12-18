"""Local, read-only viewer for saved training metrics."""

import heapq
import json
import logging
import os
import shlex
from contextlib import ExitStack
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

logger = logging.getLogger(__name__)


def load_training(
    path: Path, window: int, offset: int = 0, limit: int | None = None
) -> tuple[list[dict[str, Any]], int]:
    """Load individual games and average consecutive groups only for display."""

    def read_games(handle: Any) -> Any:
        for line in handle:
            try:
                game = json.loads(line)
            except json.JSONDecodeError:
                continue  # A running worker may be writing its last line.
            if isinstance(game, dict) and isinstance(game.get("progress"), (int, float)):
                yield game

    points: list[dict[str, Any]] = []
    count = 0
    with ExitStack() as stack:
        streams = [
            read_games(stack.enter_context(file.open(encoding="utf-8")))
            for file in sorted(path.glob("training*.jsonl"))
        ]
        games = heapq.merge(*streams, key=lambda game: game["progress"])
        while batch := list(islice(games, window)):
            count += len(batch)
            if count <= offset or (limit is not None and count > offset + limit):
                continue
            fields = {}
            for key in ("score", "steps", "reward"):
                values = [item[key] for item in batch if isinstance(item.get(key), (int, float))]
                if values:
                    fields[key] = sum(values) / len(values)
            for reason in ("self", "wall", "energy", "truncated"):
                fields[f"{reason}_rate"] = (
                    100 * sum(item.get("end_reason") == reason for item in batch) / len(batch)
                )
            points.append(
                {
                    "progress": batch[-1]["progress"],
                    "game_index": count,
                    "unit": batch[-1].get("unit"),
                    "training": fields,
                    "games": len(batch),
                }
            )
    return points, count


def load_runs(roots: list[Path], training_window: int = 100, raw_page: int = 0) -> dict[str, Any]:
    """Discover run files, preserving incomplete or malformed runs as warnings."""
    runs = []
    warnings = []
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            warnings.append(f"Directory does not exist: {root}")
            continue
        for directory, names, files in os.walk(root):
            names[:] = sorted(
                n for n in names if n not in {".git", ".venv", "__pycache__", "snapshots"}
            )
            if "metrics.jsonl" not in files:
                continue
            path = Path(directory).resolve()
            if path in seen:
                continue
            seen.add(path)
            try:
                config = json.loads((path / "config.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                warnings.append(f"{path}: cannot read config.json: {error}")
                config = {}
            records = []
            try:
                for number, line in enumerate(
                    (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines(), 1
                ):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        if isinstance(record, dict):
                            progress, unit = record.get("progress"), record.get("unit")
                            if isinstance(progress, int) and unit in {"env_steps", "generations"}:
                                snapshot = path / "snapshots" / f"{unit}_{progress:012d}"
                                if snapshot.is_dir():
                                    record["watch_command"] = shlex.join(
                                        ["uv", "run", "snake-ai", "watch", str(snapshot)]
                                    )
                            records.append(record)
                        else:
                            raise ValueError("record is not an object")
                    except ValueError as error:
                        warnings.append(f"{path}: line {number}: {error}")
            except OSError as error:
                warnings.append(f"{path}: cannot read metrics: {error}")
            games_by_progress: dict[int, list[dict[str, Any]]] = {}
            games_path = path / "evaluation-games.jsonl"
            if games_path.exists():
                try:
                    with games_path.open(encoding="utf-8") as handle:
                        for line in handle:
                            try:
                                game = json.loads(line)
                                if isinstance(game, dict) and isinstance(game.get("progress"), int):
                                    games_by_progress.setdefault(game["progress"], []).append(game)
                            except json.JSONDecodeError:
                                continue  # A writer may still be completing its last line.
                except OSError as error:
                    warnings.append(f"{path}: cannot read evaluation games: {error}")
            for record in records:
                games = games_by_progress.get(record.get("progress"), [])
                episode_count = (record.get("evaluation") or {}).get("episodes", len(games))
                if not isinstance(episode_count, int) or episode_count < 0:
                    episode_count = len(games)
                record["evaluation_games"] = games[:episode_count]
                del games[:episode_count]
            if not records:
                warnings.append(f"{path}: no readable measurements")
                continue
            try:
                training, training_count = load_training(
                    path,
                    training_window,
                    offset=raw_page * 5000 if training_window == 1 else 0,
                    limit=5000 if training_window == 1 else None,
                )
            except OSError as error:
                warnings.append(f"{path}: cannot read training games: {error}")
                training, training_count = [], 0
            test_result = None
            test_path = path / "test-evaluation.json"
            if test_path.is_file():
                try:
                    test_result = json.loads(test_path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as error:
                    warnings.append(f"{path}: cannot read independent test: {error}")
            runs.append(
                {
                    "id": str(path),
                    "name": path.name,
                    "method": config.get("method", path.parent.name),
                    "config": config,
                    "records": records,
                    "training": training,
                    "training_count": training_count,
                    "test": test_result,
                }
            )
    return {"runs": runs, "warnings": warnings}


class DashboardHandler(BaseHTTPRequestHandler):
    """Serve the application and a fresh view of the metrics on each request."""

    def __init__(self, *args: Any, roots: list[Path], **kwargs: Any) -> None:
        self.roots = roots
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        request = urlsplit(self.path)
        if request.path == "/api/runs":
            try:
                query = parse_qs(request.query)
                window = max(1, min(int(query.get("window", ["100"])[0]), 10000))
                raw_page = max(0, int(query.get("page", ["0"])[0]))
            except ValueError:
                self.send_error(400, "Invalid aggregation window")
                return
            body = json.dumps(load_runs(self.roots, window, raw_page), allow_nan=False).encode()
            content_type = "application/json; charset=utf-8"
        elif self.path in ("/", "/index.html"):
            body = Path(__file__).with_name("dashboard.html").read_bytes()
            content_type = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        logger.info(format, *args)


def serve_dashboard(roots: list[Path], port: int) -> None:
    """Serve the viewer on localhost until interrupted."""
    handler = partial(DashboardHandler, roots=roots)
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        logger.info("Dashboard: http://127.0.0.1:%s", server.server_port)
        logger.info("Reading runs from: %s", ", ".join(map(str, roots)))
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            logger.info("Dashboard stopped")
