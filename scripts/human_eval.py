"""Prepare blinded scoring forms or aggregate completed human ratings."""

import argparse
import hashlib
import json
import random
from collections import defaultdict, deque
from pathlib import Path

from src.evaluation import RATING_SCALE, RUBRICS, aggregate_ratings, csv_content, read_ratings
from src.records import write_json, write_text


def sample_for_review(outputs, section_count, question_count, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    strata = defaultdict(list)
    for row in outputs:
        if row["task"] == "summary" and row["dataset"] == "openstax":
            groups[row["id"]].append(row)
        if row["task"] == "question" and row.get("verification_status") in {"Verified", "Rejected"}:
            strata[(row["verification_status"], row["model"])].append(row)
    sections = rng.sample(list(groups), min(section_count, len(groups)))
    summary_rows = [row for section in sections for row in groups[section]]
    for rows in strata.values():
        rng.shuffle(rows)
    queues = {status: deque(deque(rows) for (group, _), rows in sorted(strata.items()) if group == status)
              for status in ("Verified", "Rejected")}
    questions = []
    while len(questions) < question_count and any(queues.values()):
        for queue in queues.values():
            if not queue or len(questions) >= question_count:
                continue
            method = queue.popleft()
            questions.append(method.popleft())
            if method:
                queue.append(method)
    result = summary_rows + questions
    rng.shuffle(result)
    return result, len(sections), len(questions)


def form_rows(outputs, seed):
    form, key = [], {}
    rating_columns = {criterion: "" for columns in RUBRICS.values() for criterion in columns}
    for row in outputs:
        key_material = f"{seed}/{row['task']}/{row['dataset']}/{row['id']}/{row['model']}"
        identity = hashlib.sha256(key_material.encode()).hexdigest()[:20]
        key[identity] = {field: row.get(field) for field in ("task", "model", "id", "dataset", "verification_status")}
        form.append({"rating_id": identity, "task": row["task"], "output": row["output"],
                     "source": row["source"], "reference_summary": row["reference"] if row["task"] == "summary" else "",
                     "expected_answer": row.get("expected_answer", ""), "attribution": row.get("attribution", ""),
                     "reviewer_code": "", **rating_columns})
    return form, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="A benchmark directory containing run.json.")
    parser.add_argument("--sections", type=int, default=30)
    parser.add_argument("--questions", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratings", type=Path, help="Aggregate a completed ratings CSV for this run.")
    args = parser.parse_args()
    if min(args.sections, args.questions) < 0:
        parser.error("Review counts must be nonnegative.")
    if args.ratings:
        manifest = json.loads((args.run / "human_key.json").read_text(encoding="utf-8"))
        ratings = read_ratings(args.ratings.read_text(encoding="utf-8-sig"), manifest)
        if not ratings:
            parser.error("The completed form has no ratings.")
        scores = aggregate_ratings(ratings)
        write_text(args.run / "human_scores.csv", csv_content(scores))
        print(f"Aggregated {len(ratings)} completed rating rows.")
        return
    benchmark = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    sampled, sections, questions = sample_for_review(benchmark["outputs"], args.sections, args.questions, args.seed)
    if not sampled:
        parser.error("This benchmark has no OpenStax summaries or QA-checked questions.")
    rows, manifest = form_rows(sampled, args.seed)
    write_text(args.run / "human_forms.csv", csv_content(rows))
    write_json(args.run / "human_key.json", manifest)
    print(f"Prepared {sections} unique OpenStax sections and {questions} QA-checked questions. {RATING_SCALE}")
    if sections < args.sections or questions < args.questions:
        print("The benchmark has fewer eligible examples than requested.")


if __name__ == "__main__":
    main()
