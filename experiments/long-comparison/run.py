"""Run the longer comparison sequentially, preserving each effective config."""

import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = ROOT / "experiments/long-comparison"
MANIFEST = EXPERIMENT / "manifest.json"
methods = ("a3c", "neat", "a2c", "ppo", "reinforce")
records = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else []

for seed in (0, 1, 2):
    for method in methods:
        if any(r["method"] == method and r["seed"] == seed and r["status"] == "completed" for r in records):
            continue
        source = (ROOT / f"experiments/dense-comparison/configs/{method}-mit.toml").read_text()
        source = source.replace("seed = 0", f"seed = {seed}")
        source = source.replace("total_timesteps = 3000000", "total_timesteps = 10000000")
        source = source.replace("generations = 300", "generations = 1000")
        config = EXPERIMENT / "configs" / f"{method}-seed-{seed}.toml"
        config.write_text(source)
        record = {
            "method": method,
            "seed": seed,
            "config": str(config.relative_to(ROOT)),
            "started": datetime.now(UTC).isoformat(),
            "status": "running",
        }
        records.append(record)
        MANIFEST.write_text(json.dumps(records, indent=2) + "\n")
        print(f"Starting {method} seed {seed}", flush=True)
        log = EXPERIMENT / "logs" / f"{method}-seed-{seed}.log"
        with log.open("w") as output:
            result = subprocess.run(
                [str(ROOT / ".venv/bin/snake-ai"), "train", method,
                 "--config", str(config), "--runs", str(EXPERIMENT / "runs")],
                cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=False,
            )
        record["finished"] = datetime.now(UTC).isoformat()
        record["exit_code"] = result.returncode
        record["status"] = "completed" if result.returncode == 0 else "failed"
        MANIFEST.write_text(json.dumps(records, indent=2) + "\n")
        print(f"Finished {method} seed {seed}: {record['status']}", flush=True)
        if result.returncode:
            subprocess.run(["notify-send", "-u", "critical", "Snake AI: Training abgebrochen",
                            f"{method}, Seed {seed}: Fehler {result.returncode}. Siehe {log}"], check=False)
            raise SystemExit(result.returncode)

subprocess.run(["notify-send", "-u", "normal", "Snake AI: Training abgeschlossen",
                "Alle 15 Trainingsläufe sind beendet."], check=False)
