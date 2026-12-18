"""Command-line entry point: python -m rag_inventory <command>. Offline by default."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import SYNTHETIC_LABEL


def _money(x) -> str:
    return "$" + format(float(x), ".2f")


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--csv", help="Inventory CSV to load (default: data/inventory.csv if present, else bundled synthetic data)")
    p.add_argument("--docs", help="Directory of .md/.txt documents (default: bundled synthetic documents)")
    p.add_argument("--provider", choices=["local", "openai"], default="local",
                   help="local (default, offline, deterministic) or openai (requires OPENAI_API_KEY and langchain-openai; paid)")
    p.add_argument("--alpha", type=float, default=None, help="Hybrid weight (1=vector, 0=keyword). Default 0.5")


def _pipeline(args):
    from .pipeline import DEFAULT_ALPHA, InventoryRAGPipeline
    alpha = DEFAULT_ALPHA if args.alpha is None else args.alpha
    return InventoryRAGPipeline.from_csv(args.csv, args.docs, provider=args.provider, alpha=alpha)


def _banner(pipe) -> None:
    print(f"[data] {pipe.data_label()} | items: {len(pipe.items)} | source: {getattr(pipe, 'source_path', '')}")
    print(f"[provider] {pipe.provider}" + (" (local deterministic extractive model, not an LLM)" if pipe.provider == "local" else ""))


def _filters(args) -> dict:
    f = {}
    for k in ("category", "supplier", "warehouse", "stock_status", "min_price", "max_price"):
        v = getattr(args, k, None)
        if v is not None:
            f[k] = v
    return f


def _print_answer(resp) -> None:
    print(f"Q: {resp.question}")
    print(f"A: {resp.answer}")
    print("Retrieved sources:")
    for r in resp.retrieved:
        cited = "*" if r.source_id in resp.citations else " "
        print(f" {cited} {r.rank}. [{r.source_id}] score={r.score:.3f} {r.document.page_content[:110]}")
    print(f"Citations: {resp.citations or '(none)'}")


DEMO_QUESTIONS = [
    ("What is the unit price of SYN-00001?", {}),
    ("Which supplier supplies the Compact Mechanical Keyboard Large M350?", {}),
    ("What is the stock status of SYN-00002?", {}),
    ("List safety gloves", {"category": "Safety Equipment"}),
    ("What is the standard supplier lead time?", {}),
    ("How quickly should out of stock items be reordered?", {}),
    ("What is the price of Quantum Flux Capacitor Deluxe?", {}),
    ("What is the warranty period for item SYN-00003?", {}),
]


def cmd_demo(args) -> int:
    pipe = _pipeline(args)
    _banner(pipe)
    print("\n=== Question answering (grounded, with citations) ===")
    for q, f in DEMO_QUESTIONS:
        resp = pipe.ask(q, k=args.k, filters=f)
        if f:
            print(f"(filters: {f})")
        _print_answer(resp)
        print()
    print("=== Metadata filtering / sorting ===")
    docs = pipe.filter_sort({"category": "Tools", "stock_status": "out_of_stock"}, sort_by="unit_price",
                            descending=True, limit=5)
    print("Top 5 out-of-stock Tools by unit price (desc):")
    for d in docs:
        m = d.metadata
        print(f"  {m['item_id']}  {m['name']}  {_money(m['unit_price'])}  {m['stock_status']}")
    print("\n=== Automated sorting by predicted category ===")
    groups = pipe.sorted_inventory()
    print(f"Sorter: {pipe.sorter_info}")
    for cat, items in groups.items():
        print(f"  {cat}: {len(items)}")
    print("Sample categorization through the LangChain sorting chain:")
    for text in ["Heavy-Duty Claw Hammer Red M200", "Eco Bubble Wrap Roll Blue M410", "Premium Desk Lamp White M123"]:
        print(f"  {text!r} -> {pipe.categorize(text)}")
    if pipe.synthetic:
        print(f"\n{SYNTHETIC_LABEL}")
    return 0


def cmd_ask(args) -> int:
    pipe = _pipeline(args)
    if not args.json:
        _banner(pipe)
    resp = pipe.ask(args.question, k=args.k, filters=_filters(args))
    if args.json:
        print(json.dumps(resp.to_dict(), indent=2))
    else:
        _print_answer(resp)
    return 0


def cmd_sort(args) -> int:
    pipe = _pipeline(args)
    _banner(pipe)
    if args.text:
        for t in args.text:
            print(f"{t!r} -> {pipe.categorize(t)}")
        return 0
    groups = pipe.sorted_inventory()
    print(f"Sorter: {pipe.sorter_info}")
    for cat, items in groups.items():
        if args.category and cat.lower() != args.category.lower():
            continue
        print(f"\n{cat}: {len(items)} items")
        for it in items[: args.limit]:
            print(f"  {it.item_id}  {it.name}")
    if args.out:
        import csv
        out = Path(args.out)
        if out.exists():
            print(f"refusing to overwrite existing file {out}", file=sys.stderr)
            return 2
        with out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["item_id", "name", "predicted_category", "labeled_category", "data_source"])
            for cat, items in groups.items():
                for it in items:
                    w.writerow([it.item_id, it.name, cat, it.category, "synthetic" if it.is_synthetic else it.data_source])
        print(f"wrote {out}")
    return 0


def cmd_filter(args) -> int:
    pipe = _pipeline(args)
    _banner(pipe)
    docs = pipe.filter_sort(_filters(args), sort_by=args.sort_by, descending=args.desc, limit=args.limit)
    print(f"{len(docs)} items shown (limit {args.limit})")
    for d in docs:
        m = d.metadata
        print(f"  {m['item_id']}  {m['name']}  {m['category']}  {m['supplier']}  {_money(m['unit_price'])}  {m['stock_status']}")
    return 0


def cmd_evaluate(args) -> int:
    from .evaluation import REPORT_DIR, render_summary, run_evaluation
    pipe = _pipeline(args)
    rep = run_evaluation(pipe, report_dir=Path(args.report_dir) if args.report_dir else REPORT_DIR)
    print(render_summary(rep))
    print(f"Reports written to {args.report_dir or REPORT_DIR}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m rag_inventory",
                                     description="Offline RAG inventory showcase: QA, sorting, evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="Run the offline demo: QA, filtering, sorting")
    _add_common(d)
    d.add_argument("-k", type=int, default=5)
    d.set_defaults(func=cmd_demo)

    a = sub.add_parser("ask", help="Ask a question")
    _add_common(a)
    a.add_argument("question")
    a.add_argument("-k", type=int, default=5)
    a.add_argument("--category")
    a.add_argument("--supplier")
    a.add_argument("--warehouse")
    a.add_argument("--stock-status", dest="stock_status", choices=["in_stock", "low_stock", "out_of_stock"])
    a.add_argument("--min-price", dest="min_price", type=float)
    a.add_argument("--max-price", dest="max_price", type=float)
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_ask)

    s = sub.add_parser("sort", help="Automated sorting / categorization")
    _add_common(s)
    s.add_argument("--text", nargs="*", help="Free-text item descriptions to categorize")
    s.add_argument("--category", help="Show only this predicted category")
    s.add_argument("--limit", type=int, default=5)
    s.add_argument("--out", help="Write sorted inventory CSV to this new file (won't overwrite)")
    s.set_defaults(func=cmd_sort)

    f = sub.add_parser("filter", help="Metadata filtering and sorting")
    _add_common(f)
    f.add_argument("--category")
    f.add_argument("--supplier")
    f.add_argument("--warehouse")
    f.add_argument("--stock-status", dest="stock_status", choices=["in_stock", "low_stock", "out_of_stock"])
    f.add_argument("--min-price", dest="min_price", type=float)
    f.add_argument("--max-price", dest="max_price", type=float)
    f.add_argument("--sort-by", dest="sort_by", default="item_id",
                   choices=["item_id", "name", "unit_price", "quantity", "category", "supplier"])
    f.add_argument("--desc", action="store_true")
    f.add_argument("--limit", type=int, default=10)
    f.set_defaults(func=cmd_filter)

    e = sub.add_parser("evaluate", help="Run the evaluation harness and write reports")
    _add_common(e)
    e.add_argument("--report-dir", help="Output directory (default rag_inventory/reports)")
    e.set_defaults(func=cmd_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:  # provider errors etc.
        from .llm import ProviderError
        if isinstance(exc, (ProviderError, FileNotFoundError)):
            print(f"error: {exc}", file=sys.stderr)
            return 2
        raise


if __name__ == "__main__":
    sys.exit(main())
