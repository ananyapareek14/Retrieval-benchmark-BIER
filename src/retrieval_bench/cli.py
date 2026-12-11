"""Command-line entry point: `retrieval-bench eval`."""

from __future__ import annotations

import argparse
from pathlib import Path

from retrieval_bench.config import load_config, load_method_config
from retrieval_bench.runner import new_results_dir, run_one

DEFAULT_CONFIG = Path("configs/scifact.yaml")
METHODS_DIR = Path("configs/methods")
DEFAULT_RESULTS = Path("results")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="retrieval-bench")
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("eval", help="run methods on a dataset")
    ev.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="dataset config YAML")
    ev.add_argument(
        "--methods",
        type=Path,
        nargs="+",
        default=None,
        help="method config YAMLs (default: every file in configs/methods/)",
    )
    ev.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    bench = load_config(args.config)
    method_files: list[Path] = args.methods or sorted(METHODS_DIR.glob("*.yaml"))
    if not method_files:
        raise SystemExit(f"no method configs found in {METHODS_DIR}")

    out_root = new_results_dir(args.results_dir)
    print(f"results -> {out_root}")
    for method_file in method_files:
        method = load_method_config(method_file)
        for seed in method.seeds:
            summary = run_one(bench, method, seed, out_root, [args.config, method_file])
            scores = "  ".join(f"{name}={value:.4f}" for name, value in summary["scores"].items())
            lat = summary["query_latency"]
            print(
                f"{summary['dataset']}/{method.name} seed={seed}  {scores}  "
                f"index={summary['index_time_s']:.1f}s  "
                f"query p50={lat['p50_ms']:.1f}ms p95={lat['p95_ms']:.1f}ms"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
