"""Benchmark CPU NEAT training and synthetic initial-topology GPU inference.

Run from the repository root: .venv/bin/python benchmarks/neat_benchmark.py
The GPU microbenchmark is NOT a GPU implementation of NEAT training.
"""

import argparse
import json
import re
import subprocess
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
INI = ROOT / "experiments/dense-comparison/configs/neat-mit.ini"


def cpu_run(
    population: int, episodes: int, generations: int, workers: int, backend: str, batch: int
) -> dict:
    with tempfile.TemporaryDirectory(prefix="snake-neat-bench-") as temp:
        folder = Path(temp)
        ini = folder / "neat.ini"
        ini.write_text(re.sub(r"(?m)^pop_size\s*=.*$", f"pop_size = {population}", INI.read_text()))
        config = folder / "neat.toml"
        config.write_text(
            "[env]\nlocal_awareness = true\nmax_episode_steps = 10000\n"
            f'[train]\nneat_config = "{ini}"\ngenerations = {generations}\n'
            f"episodes = {episodes}\nseed = 0\nsnapshot_every = {generations}\n"
            f'workers = {workers}\nbackend = "{backend}"\ngpu_batch_size = {batch}\n'
        )
        start = time.perf_counter()
        subprocess.run(
            [
                str(ROOT / ".venv/bin/snake-ai"),
                "train",
                "neat",
                "--config",
                str(config),
                "--runs",
                str(folder / "runs"),
            ],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
        )
        elapsed = time.perf_counter() - start
        paths = list((folder / "runs").glob("neat/*/metrics.jsonl"))
        if len(paths) != 1:
            raise RuntimeError("Could not locate benchmark metrics")
        rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
        return {
            "population": population,
            "episodes": episodes,
            "generations": generations,
            "wall_seconds": round(elapsed, 3),
            "trainer_seconds": rows[-1]["wall_seconds"],
            "env_steps": int(sum(r.get("env_steps", 0) for r in rows)),
        }


def gpu_run(population: int, episodes: int, iterations: int) -> dict:
    # Independent dense 110->3 feed-forward networks, one per genome, and
    # simultaneous observations for its games. This covers initial topology only.
    device = torch.device("cuda")
    torch.manual_seed(0)
    x = torch.rand((population, episodes, 110), device=device)
    weights = torch.randn((population, 110, 3), device=device)
    bias = torch.randn((population, 1, 3), device=device)

    def forward():
        # neat-python's tanh activation uses tanh(2.5 * input).
        return torch.argmax(torch.tanh(2.5 * (torch.bmm(x, weights) + bias)), dim=2)

    for _ in range(20):
        forward()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        forward()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "population": population,
        "episodes": episodes,
        "batch": population * episodes,
        "iterations": iterations,
        "seconds": round(elapsed, 6),
        "us_per_batch": round(elapsed * 1e6 / iterations, 2),
        "actions_per_second": round(population * episodes * iterations / elapsed),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--populations", type=int, nargs="+", default=[256, 1024, 2048])
    parser.add_argument("--episodes", type=int, nargs="+", default=[5, 20])
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--training-backend", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--gpu-batch-size", type=int, default=1024)
    parser.add_argument("--gpu-only", action="store_true")
    parser.add_argument("--training-only", "--cpu-only", dest="training_only", action="store_true")
    args = parser.parse_args()
    if (
        min(
            *args.populations,
            *args.episodes,
            args.generations,
            args.workers,
            args.iterations,
            args.gpu_batch_size,
        )
        < 1
    ):
        parser.error("all sizes must be positive")
    if args.gpu_only and args.training_only:
        parser.error("choose at most one of --gpu-only and --training-only")
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        ),
        flush=True,
    )
    if not args.training_only:
        if not torch.cuda.is_available():
            raise SystemExit(
                "CUDA unavailable; run with GPU access or use --training-only with the CPU backend"
            )
        for population in args.populations:
            for episodes in args.episodes:
                print(
                    json.dumps(
                        {
                            "kind": "gpu_synthetic_inference",
                            **gpu_run(population, episodes, args.iterations),
                        }
                    ),
                    flush=True,
                )
    if not args.gpu_only:
        for population in args.populations:
            for episodes in args.episodes:
                print(
                    json.dumps(
                        {
                            "kind": f"{args.training_backend}_full_training",
                            **cpu_run(
                                population,
                                episodes,
                                args.generations,
                                args.workers,
                                args.training_backend,
                                args.gpu_batch_size,
                            ),
                        }
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
