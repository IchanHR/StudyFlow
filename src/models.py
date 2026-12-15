"""Local model loading and token-budgeted generation."""

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

TASKS = {
    "bart": ("bart-summary", "facebook/bart-base", "bart", 1024, ""),
    "t5": ("t5-summary", "google-t5/t5-base", "t5", 512, "summarize: "),
    "distilbart": ("distilbart-summary", "sshleifer/distilbart-cnn-6-6", "bart", 1024, ""),
}
DOWNLOADS = {
    "bertscore": ("bertscore", "distilbert/distilbert-base-uncased"),
}


def configured_path(variable: str, default: str | Path) -> Path:
    path = Path(os.getenv(variable, str(default))).expanduser()
    return path if path.is_absolute() else ROOT / path


def model_path(key: str) -> Path:
    folder = configured_path("STUDY_MODEL_DIR", "models")
    if key in TASKS:
        return folder / TASKS[key][0]
    return folder / DOWNLOADS[key][0]


def checkpoint_metadata(path: Path) -> dict:
    try:
        metadata = json.loads((path / "study_checkpoint.json").read_text(encoding="utf-8"))
        return metadata if isinstance(metadata, dict) else {}
    except (OSError, ValueError):
        return {}


def model_status(key: str) -> tuple[bool, str]:
    if key in {"lead", "textrank"}:
        return True, "Ready"
    path = model_path(key)
    if not (path / "config.json").is_file():
        return False, f"Local checkpoint missing at {path.name}."
    if not any(path.glob("*.safetensors")):
        return False, f"SafeTensor weights missing at {path.name}."
    if key in TASKS:
        metadata = checkpoint_metadata(path)
        if (metadata.get("task") != key or metadata.get("base_model") != TASKS[key][1]
                or not metadata.get("trained_steps")):
            return False, f"A completed {key} training manifest is missing."
    from importlib.util import find_spec

    if not all(find_spec(package) for package in ("torch", "transformers")):
        return False, "Install the machine-learning dependencies."
    return True, "Local checkpoint ready"


def device_name() -> str:
    preference = os.getenv("STUDY_DEVICE", "auto").lower()
    if preference not in {"auto", "cpu", "cuda"}:
        raise ValueError("STUDY_DEVICE must be auto, cpu, or cuda.")
    if preference == "cpu":
        return "cpu"
    try:
        import torch
    except (ImportError, OSError):
        if preference == "cuda":
            raise RuntimeError("CUDA requires a CUDA-enabled PyTorch installation.") from None
        return "cpu"
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check PyTorch and the NVIDIA driver.")
    return "cuda" if torch.cuda.is_available() else "cpu"


class Generator:
    def __init__(self, key: str, path: Path, device: str, limit: int | None = None):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.key, self.device = key, device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True).to(device).eval()
        _, _, architecture, maximum, self.prefix = TASKS[key]
        if self.model.config.model_type != architecture:
            raise ValueError(f"Expected a {architecture} checkpoint for {key}.")
        metadata = checkpoint_metadata(path)
        self.limit = min(limit or maximum, maximum, metadata.get("max_input", maximum))
        # Generate as long as the targets the model was trained on.
        self.max_new = metadata.get("training_settings", {}).get("max_target", 160)

    def fits(self, text: str) -> bool:
        return len(self.tokenizer.encode(self.prefix + text, verbose=False)) <= self.limit

    def generate(self, text: str, truncate: bool = False) -> str:
        import torch

        # truncate keeps only the first tokens, the way training reads each article.
        inputs = self.tokenizer(self.prefix + text, return_token_type_ids=False, return_tensors="pt",
                                truncation=truncate, max_length=self.limit if truncate else None,
                                verbose=False).to(self.device)
        length = inputs.input_ids.shape[-1]
        if length > self.limit:
            raise ValueError(f"The input is {length} tokens for a {self.limit}-token budget.")
        with torch.inference_mode():
            # Passing generation_config stops transformers rebuilding it from config.json, where DistilBART has nulls.
            output = self.model.generate(**inputs, generation_config=self.model.generation_config,
                                         max_new_tokens=self.max_new, do_sample=False, num_beams=2,
                                         no_repeat_ngram_size=3, early_stopping=True,  # BART's config sets these, T5's does not
                                         min_length=0, length_penalty=1.0)  # every model decodes under the same length rules
        return tidy(self.tokenizer.decode(output[0], skip_special_tokens=True))


def tidy(text: str) -> str:
    """Remove [math] placeholders and cut a trailing half sentence after the last complete one."""
    from src.preprocessing import sentence_pipeline

    # shortcut: hides arXiv math placeholders, drop if summaries need formulas
    text = re.sub(r" ?\[math\]", "", text).strip()
    complete = lambda part: part.rstrip("\"')]")[-1:] in {".", "!", "?"}
    if text and not complete(text):
        ends = [sentence.end_char for sentence in sentence_pipeline()(text).sents if complete(sentence.text.strip())]
        if ends:
            text = text[:ends[-1]].strip()
    return text


def require_model(key: str) -> Path:
    available, status = model_status(key)
    if not available:
        raise RuntimeError(status)
    return model_path(key)


def load_generator(key: str, device: str | None = None) -> Generator:
    return Generator(key, require_model(key), device or device_name())

