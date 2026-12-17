"""Command-line interface for PamojaRAG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import BENCHMARKS, Settings
from .data import prepare_all, write_jsonl
from .embedder import OnnxEmbedder
from .experiments import (MAIN_SPECS, SPEC_BY_ID, run_all, run_all_human_eval, run_k_sensitivity)
from .human_eval import serve_human_eval, summarize_human_eval
from .metrics import aggregate


def _parse_suites(value: str) -> tuple[str, ...]:
    if value == "all":
        return ("main", "k", "reliability")
    return tuple(part.strip() for part in value.split(",") if part.strip())


def cmd_prepare(args: argparse.Namespace) -> None:
    stats = prepare_all(force=args.force)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def cmd_run(args: argparse.Namespace) -> None:
    settings = Settings()
    if args.k is not None:
        settings.calibration_k = args.k
    embedder = OnnxEmbedder.from_settings(settings)
    from .pipeline import BenchmarkData, BenchmarkPipeline, PipelineConfig

    data = BenchmarkData(args.benchmark, embedder, settings, progress=args.progress)
    if args.config in SPEC_BY_ID:
        cfg = SPEC_BY_ID[args.config]["config"]
        if args.k is not None:
            cfg.calibration_k = args.k
            cfg.name = f"{cfg.name}_k{args.k}"
    else:
        cfg = PipelineConfig(name="custom")
    pipe = BenchmarkPipeline(data, cfg)
    info = pipe.fit()
    res = pipe.predict(args.split, limit=args.limit)
    print(f"fit {info.get('total_fit_seconds', 0):.2f}s | {len(res['records'])} queries | "
          f"{res['avg_total_ms']:.1f} ms/query")
    print(json.dumps(aggregate(res["records"]), ensure_ascii=False, indent=2))
    if args.out:
        write_jsonl(Path(args.out), res["records"])
        print(f"saved records -> {args.out}")
    elif args.print_queries:
        for rec in res["records"][: args.print_queries]:
            print(f"- {rec['qid']} [{rec['qtype']}] {rec['question']}\n    gold={rec['answers']} "
                  f"pred={rec['answer']!r} rank={rec['gold_rank']}")


def cmd_experiments(args: argparse.Namespace) -> None:
    settings = Settings()
    benchmarks = list(BENCHMARKS) if args.benchmark == "all" else [args.benchmark]
    suites = _parse_suites(args.suite)
    embedder = OnnxEmbedder.from_settings(settings)
    from .pipeline import BenchmarkData

    for bench in benchmarks:
        if args.suite == "k":
            data = BenchmarkData(bench, embedder, settings, progress=True)
            k_vals = [int(x) for x in args.k_values.split(",")] if args.k_values else None
            run_k_sensitivity(bench, settings, embedder, data, k_values=k_vals, force=args.force)
        elif args.suite == "main":
            run_all(bench, settings, suites=("main",), force=args.force)
        elif args.suite == "reliability":
            run_all(bench, settings, suites=("reliability",), force=args.force)
        else:
            run_all(bench, settings, suites=suites, force=args.force)
    if "main" in suites or args.suite == "all":
        from .experiments import run_all_human_eval

        if all((settings.results_dir / b / "pamoja_full_test_records.jsonl").exists() for b in BENCHMARKS):
            meta = run_all_human_eval(settings)
            print(f"blind human-eval items: {meta.get('n_items')} -> {meta.get('items_path')}")


def cmd_human_eval(args: argparse.Namespace) -> None:
    settings = Settings()
    if args.action == "make":
        meta = run_all_human_eval(settings, n_per_benchmark=args.n)
        print(json.dumps(meta, ensure_ascii=False, indent=2))
    elif args.action == "serve":
        serve_human_eval(settings.results_dir, host=args.host, port=args.port)
    elif args.action == "summarize":
        summary = summarize_human_eval(settings.results_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if summary.get("status") == "no_annotations":
            print("No annotations yet. Run `human-eval serve` and complete the blind annotation first.")


def cmd_figures(args: argparse.Namespace) -> None:
    from .figures import make_all_figures

    settings = Settings()
    paths = make_all_figures(settings.results_dir, settings.figures_dir)
    for p in paths:
        print(f"figure -> {p}")


def cmd_list_configs(args: argparse.Namespace) -> None:
    for spec in MAIN_SPECS:
        print(f"{spec['id']:<26} {spec['label']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pamoja-rag", description="PamojaRAG: low-resource RAG with A*/MCTS path search and few-shot calibration.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="Download raw data (if missing) and build processed benchmarks")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("run", help="Fit one pipeline configuration and predict on a split")
    p.add_argument("--benchmark", choices=BENCHMARKS, required=True)
    p.add_argument("--config", default="pamoja_full")
    p.add_argument("--split", choices=("test", "cal"), default="test")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--k", type=int, default=None, help="override calibration_k")
    p.add_argument("--out", default="")
    p.add_argument("--print-queries", type=int, default=0)
    p.add_argument("--progress", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("experiments", help="Run main comparison / ablations, k-sensitivity and reliability")
    p.add_argument("--benchmark", choices=[*BENCHMARKS, "all"], default="all")
    p.add_argument("--suite", choices=("main", "k", "reliability", "all"), default="all")
    p.add_argument("--force", action="store_true")
    p.add_argument("--k-values", default="")
    p.set_defaults(func=cmd_experiments)

    p = sub.add_parser("human-eval", help="Blind human evaluation: sample items, annotate, summarize")
    p.add_argument("action", choices=("make", "serve", "summarize"))
    p.add_argument("--n", type=int, default=12, help="items per benchmark for `make`")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5057)
    p.set_defaults(func=cmd_human_eval)

    p = sub.add_parser("figures", help="Generate paper figures from saved results")
    p.set_defaults(func=cmd_figures)

    p = sub.add_parser("list-configs", help="List main experiment configurations")
    p.set_defaults(func=cmd_list_configs)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
