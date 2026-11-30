"""Prepare reproducible local arXiv, SQuAD, OpenStax, and team evaluation data."""

import argparse
import hashlib
import json
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, unquote
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

from src.concepts import phrase_pattern
from src.preprocessing import extract
from src.records import assert_disjoint, write_json, write_jsonl

ARXIV = "ccdv/arxiv-summarization"
SQUAD = "rajpurkar/squad"
DU_REVISION = "8211129a3e97d29f3e4563e35f65e4a892f70ef0"
DU_SOURCE = f"https://raw.githubusercontent.com/xinyadu/nqg/{DU_REVISION}/data"
TEXTBOOKS = {
    "biology-2e": ("osbooks-biology-bundle", "d2779c2edf", "Mary Ann Clark, Matthew Douglas, Jung Choi"),
    "psychology-2e": ("osbooks-psychology", "e061043bf2", "Rose M. Spielman, William J. Jenkins, Marilyn D. Lovett"),
}
COLLECTION_NS = {"col": "http://cnx.rice.edu/collxml", "md": "http://cnx.rice.edu/mdml"}
CC_BY = "https://creativecommons.org/licenses/by/4.0/"


def fetch(url: str) -> bytes:
    with urlopen(Request(url, headers={"User-Agent": "Academic-NLP-Study-Lab/1"}), timeout=60) as response:
        return response.read()


def article_key(text):
    return " ".join(unicodedata.normalize("NFC", unquote(text)).replace("_", " ").casefold().split())


def squad_attribution(title):
    article = quote(title.replace(" ", "_"))
    return (f"Source passage by Wikipedia contributors, https://en.wikipedia.org/wiki/{article}. "
            "Questions and answer annotations from SQuAD 1.1 by Rajpurkar et al., "
            "https://huggingface.co/datasets/rajpurkar/squad. CC BY-SA 4.0 "
            "(https://creativecommons.org/licenses/by-sa/4.0/). Article splits follow Du et al. (2017).")


def du_splits():
    names = {"train": "train", "validation": "dev", "test": "test"}
    output = {}
    for split, file in names.items():
        raw = fetch(f"{DU_SOURCE}/doclist-{file}.txt").decode("utf-8-sig")
        output[split] = {article_key(line) for line in raw.splitlines() if line.strip()}
    assert_disjoint(output)
    return output


def squad_rows(source_rows, groups):
    active = {article: split for split, articles in groups.items() for article in articles}
    output = defaultdict(list)
    questions = set()
    for row in source_rows:
        article = article_key(row["title"])
        if article not in active:
            raise ValueError(f"SQuAD title missing from the published split lists: {row['title']}")
        if row["id"] in questions:
            raise ValueError(f"Duplicate SQuAD question ID: {row['id']}")
        questions.add(row["id"])
        valid = [(answer, start) for answer, start in zip(row["answers"]["text"], row["answers"]["answer_start"])
                 if answer and start >= 0 and row["context"][start:start + len(answer)] == answer]
        if not valid:
            raise ValueError(f"No valid answer span for SQuAD question {row['id']}.")
        answer, start = valid[0]
        output[active[article]].append({"id": row["id"], "article": article, "title": row["title"],
            "context": row["context"], "answer": answer, "answer_start": start,
            "answers": list(dict.fromkeys(text for text, _ in valid)), "question": row["question"],
            "attribution": squad_attribution(row["title"])})
    for split, articles in groups.items():
        difference = articles - {row["article"] for row in output[split]}
        if difference:
            raise ValueError(f"Unused published {split} titles: {sorted(difference)[:12]}")
    return dict(output)


def prepare_squad(args, directory):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    revision = HfApi().dataset_info(SQUAD, revision=args.revision).sha
    official = load_dataset(SQUAD, revision=revision)
    groups = du_splits()
    from itertools import chain

    rows = squad_rows(chain(official["train"], official["validation"]), groups)
    for split, examples in rows.items():
        write_jsonl(directory / f"{split}.jsonl", examples)
    write_json(directory / "manifest.json", {
        "dataset": SQUAD, "revision": revision, "du_split_revision": DU_REVISION,
        "counts": {split: len(items) for split, items in rows.items()},
        "article_counts": {split: len(articles) for split, articles in groups.items()},
    })


def prepare_arxiv(args, directory):
    from datasets import load_dataset
    from huggingface_hub import HfApi

    revision = HfApi().dataset_info(ARXIV, revision=args.revision).sha
    split_sizes = {"train": args.train_size, "validation": args.validation_size, "test": args.test_size}
    if min(split_sizes.values()) < 1:
        raise ValueError("The three subset sizes must be positive.")
    results = {}
    for split, size in split_sizes.items():
        dataset = load_dataset(ARXIV, split=split, revision=revision, streaming=True)
        chosen = {}
        print(f"Sampling {size} articles from {split} at {revision}", flush=True)
        for row in dataset.shuffle(seed=args.seed, buffer_size=256):
            source, reference = row["article"].strip(), row["abstract"].strip()
            if not source or not reference:
                continue
            identifier = hashlib.sha256(" ".join(source.split()).encode()).hexdigest()
            chosen.setdefault(identifier, {"id": identifier, "source": source, "reference": reference,
                "attribution": f"arXiv article and abstract distributed by https://huggingface.co/datasets/{ARXIV}, "
                               f"revision {revision}. Dataset described by Cohan et al. (2018)."})
            if len(chosen) == size:
                break
        if len(chosen) != size:
            raise ValueError(f"Requested {size} articles from {split}, found only {len(chosen)}.")
        results[split] = chosen
    assert_disjoint({split: set(rows) for split, rows in results.items()})
    for split, rows in results.items():
        write_jsonl(directory / f"{split}.jsonl", list(rows.values()))
    write_json(directory / "manifest.json", {"dataset": ARXIV, "revision": revision,
        "seed": args.seed, "shuffle_buffer": 256, "counts": split_sizes})


def local_tag(node):
    return node.tag.rsplit("}", 1)[-1]


def xml_text(node):
    return " ".join("".join(node.itertext()).split())


def paragraphs(node, exclusions=()):
    tag = local_tag(node)
    role = node.get("class", "").casefold().split()
    review = {"exercise", "review", "review-questions", "critical-thinking", "critical-thinking-questions",
              "personal-application", "section-exercises", "references"}
    if tag in {"exercise", "figure", "media", "table", "glossary", *exclusions} or (
        "summary" in exclusions and review.intersection(role)
    ) or (
        "summary" in exclusions and ({"summary", "section-summary"} & set(role))
    ):
        return
    if tag in {"title", "para", "item"}:
        if text := xml_text(node):
            yield text
        return
    for child in node:
        yield from paragraphs(child, exclusions)


def parse_module(data):
    root = ET.fromstring(data)
    content = next((child for child in root if local_tag(child) == "content"), None)
    title = next((xml_text(child) for child in root if local_tag(child) == "title"), "")
    if content is None:
        raise ValueError(f"OpenStax module {title!r} has no content.")
    summaries = [node for node in content.iter() if local_tag(node) == "summary" or (
        {"summary", "section-summary"} & set(node.get("class", "").casefold().split())
    )]
    reference = "\n\n".join(
        item for node in summaries for item in (
            [xml_text(node)] if local_tag(node) == "para" else
            [text for child in node if local_tag(child) != "title" for text in paragraphs(child)]
        ) if item
    )
    terms = [xml_text(term) for glossary in root.iter() if local_tag(glossary) == "glossary"
             for definition in glossary if local_tag(definition) == "definition"
             for term in definition if local_tag(term) == "term"]
    return title, "\n\n".join(paragraphs(content, ("summary",))), reference, terms


def openstax_chapters(collection):
    for node in collection.iterfind(".//col:subcollection", COLLECTION_NS):
        modules = node.findall("./col:content/col:module", COLLECTION_NS)
        if modules:
            yield node.findtext("md:title", namespaces=COLLECTION_NS), [
                module.attrib["document"] for module in modules]


def prepare_openstax(args, directory):
    if args.chapters < 1:
        raise ValueError("Choose at least one chapter per textbook.")
    all_rows, books = [], []
    for book, (repository, revision, authors) in TEXTBOOKS.items():
        raw = f"https://raw.githubusercontent.com/openstax/{repository}/{revision}"
        collection = ET.fromstring(fetch(f"{raw}/collections/{book}.collection.xml"))
        license_element = collection.find(".//md:license", COLLECTION_NS)
        if license_element is None or license_element.get("url", "").replace("http:", "https:") != CC_BY:
            raise ValueError(f"The archived {book} edition did not declare CC BY 4.0.")
        title = collection.findtext(".//md:title", namespaces=COLLECTION_NS)
        attribution = (f"Adapted from {title} by {authors}, OpenStax, CC BY 4.0 ({CC_BY}). "
                       f"Archived source: https://github.com/openstax/{repository}/tree/{revision}. "
                       "Study Lab extracted prose and reformatted the module summaries and glossary terms.")
        books.append({"book": book, "revision": revision, "license": CC_BY, "attribution": attribution})
        for chapter, modules in list(openstax_chapters(collection))[:args.chapters]:
            print(f"Reading {title} · {chapter}", flush=True)
            urls = [f"{raw}/modules/{module}/index.cnxml" for module in modules]
            with ThreadPoolExecutor(max_workers=4) as pool:
                parsed = [parse_module(data) for data in pool.map(fetch, urls)]
            glossary = list(dict.fromkeys(term for *_, terms in parsed for term in terms if term))
            chapter_rows = []
            for module, url, (heading, source, reference, own_terms) in zip(modules, urls, parsed):
                if not source or not reference:
                    continue  # Introduction modules have no annotated section summary.
                terms = [term for term in dict.fromkeys([*own_terms, *glossary])
                         if phrase_pattern(term).search(source)]
                chapter_rows.append({"id": f"{book}/{module}", "book": book, "chapter": chapter,
                    "section": heading, "source": source, "reference": reference, "concepts": terms,
                    "source_url": url, "attribution": attribution})
            if not chapter_rows:
                raise ValueError(f"No paired section summaries were recovered for {title} · {chapter}.")
            all_rows.extend(chapter_rows)
    write_jsonl(directory / "test.jsonl", all_rows)
    write_json(directory / "manifest.json", {"dataset": "OpenStax", "books": books,
                                           "sections": len(all_rows), "chapters_per_book": args.chapters})


def prepare_team(args, directory):
    manifest = args.manifest.resolve()
    entries = json.loads(manifest.read_text(encoding="utf-8"))["materials"]
    rows = []
    for position, entry in enumerate(entries, 1):
        if entry.get("consent") is not True or entry.get("reviewed_for_personal_information") is not True:
            raise ValueError(f"Team entry {position} needs confirmed consent and a personal-information review.")
        path = (manifest.parent / entry["path"]).resolve()
        if not path.is_relative_to(manifest.parent):
            raise ValueError(f"Team entry {position} must be inside the manifest directory.")
        document = extract(path.name, path.read_bytes())
        if any("has no" in warning for warning in document.warnings):
            print(f"Team entry {position} has unreadable source units. Review the original material.", flush=True)
        rows.append({"id": f"team-{position:03}", "source": document.text,
                      "units": [{"reference": unit.reference, "text": unit.text} for unit in document.units],
                      "reference": entry.get("reference_summary"), "concepts": entry.get("reference_concepts", []),
                      "extraction_warnings": list(document.warnings)})
    if not rows:
        raise ValueError("The manifest contains no team materials.")
    write_jsonl(directory / "test.jsonl", rows)
    write_json(directory / "manifest.json", {"dataset": "Team materials", "count": len(rows)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"), help="Parent directory of the dataset folders.")
    sub = parser.add_subparsers(dest="dataset", required=True)
    arxiv = sub.add_parser("arxiv")
    arxiv.add_argument("--revision")
    arxiv.add_argument("--train-size", type=int, default=1200)
    arxiv.add_argument("--validation-size", type=int, default=150)
    arxiv.add_argument("--test-size", type=int, default=150)
    arxiv.add_argument("--seed", type=int, default=42)
    squad = sub.add_parser("squad")
    squad.add_argument("--revision")
    openstax = sub.add_parser("openstax")
    openstax.add_argument("--chapters", type=int, default=6)
    team = sub.add_parser("team")
    team.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    tasks = {"arxiv": prepare_arxiv, "squad": prepare_squad, "openstax": prepare_openstax, "team": prepare_team}
    try:
        tasks[args.dataset](args, args.output / args.dataset)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset preparation failed. {exc}\n")


if __name__ == "__main__":
    main()
