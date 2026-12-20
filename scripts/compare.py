"""Compare two models from saved benchmark runs with a paired bootstrap (A minus B, 95% interval)."""

import argparse
import csv
from pathlib import Path

from src.evaluation import paired_bootstrap
from src.summarization import MODELS


def item_scores(folder: Path, model: str, dataset: str, metric: str) -> dict[str, float]:
    with (folder / "outputs.csv").open(encoding="utf-8") as file:
        return {row["id"]: float(row[metric]) for row in csv.DictReader(file)
                if row["scored"] == "True" and row["dataset"] == dataset and row["model"] == MODELS[model]
                and row.get(metric)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", nargs=2, required=True, metavar=("RUN", "MODEL"), help="Run folder and model key.")
    parser.add_argument("--b", nargs=2, required=True, metavar=("RUN", "MODEL"))
    parser.add_argument("--dataset", required=True, choices=["arxiv", "openstax"])
    parser.add_argument("--metric", default="rouge1")
    args = parser.parse_args()
    if args.a[1] not in MODELS or args.b[1] not in MODELS:
        parser.error(f"Models must be one of {', '.join(MODELS)}.")
    csv.field_size_limit(2**31 - 1)  # outputs.csv holds whole source texts
    a, b = (item_scores(Path(run), model, args.dataset, args.metric) for run, model in (args.a, args.b))
    diff, low, high, n = paired_bootstrap(a, b)
    print(f"{args.dataset} {args.metric}: {args.a[1]} ({args.a[0]}) - {args.b[1]} ({args.b[0]}) = "
          f"{diff:+.3f} [{low:+.3f}, {high:+.3f}] (n={n})")


if __name__ == "__main__":
    main()
