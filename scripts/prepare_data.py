"""Prepare reproducible local arXiv and OpenStax summarization data."""

import argparse
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET

from src.records import assert_disjoint, write_json, write_jsonl

ARXIV = "ccdv/arxiv-summarization"
TEXTBOOKS = {
    "biology-2e": ("osbooks-biology-bundle", "d2779c2edf", "Mary Ann Clark, Matthew Douglas, Jung Choi"),
    "psychology-2e": ("osbooks-psychology", "e061043bf2", "Rose M. Spielman, William J. Jenkins, Marilyn D. Lovett"),
}
COLLECTION_NS = {"col": "http://cnx.rice.edu/collxml", "md": "http://cnx.rice.edu/mdml"}
CC_BY = "https://creativecommons.org/licenses/by/4.0/"


def fetch(url: str) -> bytes:
    with urlopen(Request(url, headers={"User-Agent": "StudyFlow/1"}), timeout=60) as response:
        return response.read()


CITES = r"@xcite(?:[ \t]*[,;][ \t]*@xcite)*"


def clean_arxiv(text: str) -> str:
    """Undo the dataset's tokenization: citation and maths markers, spaces around punctuation."""
    text = re.sub(rf"[ \t]*[\[(][ \t]*{CITES}[ \t]*[\])]", "", text)
    text = re.sub(rf"[ \t]*{CITES}", "", text)
    text = re.sub(r"@xmath\d+", "[math]", text)
    text = re.sub(r"[ \t]+([,.;:?!)\]]|'s\b)", r"\1", text)
    text = re.sub(r"([(\[])[ \t]+", r"\1", text)
    lines = (" ".join(line.split()) for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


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
            source, reference = clean_arxiv(row["article"]), clean_arxiv(row["abstract"])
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
        "seed": args.seed, "shuffle_buffer": 256, "counts": split_sizes, "cleaning": "clean_arxiv v1"})


def local_tag(node):
    return node.tag.rsplit("}", 1)[-1]


def xml_text(node):
    # Removes empty brackets left by stripped figure links.
    return re.sub(r"\s*\(\s*\)", "", " ".join("".join(node.itertext()).split()))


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
                       "StudyFlow extracted prose and reformatted the module summaries.")
        books.append({"book": book, "revision": revision, "license": CC_BY, "attribution": attribution})
        for chapter, modules in list(openstax_chapters(collection))[:args.chapters]:
            print(f"Reading {title} · {chapter}", flush=True)
            urls = [f"{raw}/modules/{module}/index.cnxml" for module in modules]
            with ThreadPoolExecutor(max_workers=4) as pool:
                parsed = [parse_module(data) for data in pool.map(fetch, urls)]
            chapter_rows = []
            for module, url, (heading, source, reference, _) in zip(modules, urls, parsed):
                if not source or not reference:
                    continue  # Introduction modules have no annotated section summary.
                chapter_rows.append({"id": f"{book}/{module}", "book": book, "chapter": chapter,
                    "section": heading, "source": source, "reference": reference,
                    "source_url": url, "attribution": attribution})
            if not chapter_rows:
                raise ValueError(f"No paired section summaries were recovered for {title} · {chapter}.")
            all_rows.extend(chapter_rows)
    write_jsonl(directory / "test.jsonl", all_rows)
    write_json(directory / "manifest.json", {"dataset": "OpenStax", "books": books,
                                           "sections": len(all_rows), "chapters_per_book": args.chapters})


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
    openstax = sub.add_parser("openstax")
    openstax.add_argument("--chapters", type=int, default=6)
    args = parser.parse_args()
    tasks = {"arxiv": prepare_arxiv, "openstax": prepare_openstax}
    try:
        tasks[args.dataset](args, args.output / args.dataset)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset preparation failed. {exc}\n")


if __name__ == "__main__":
    main()
