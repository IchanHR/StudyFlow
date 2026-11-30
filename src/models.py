"""Local model loading and token-budgeted generation."""

import json
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

TASKS = {
    "bart": ("bart-summary", "facebook/bart-base", "bart", 1024, ""),
    "t5": ("t5-summary", "google-t5/t5-base", "t5", 512, "summarize: "),
    "questions": ("t5-questions", "google-t5/t5-base", "t5", 512, ""),
    "qa-research": ("qa-research", "distilbert/distilbert-base-cased", "distilbert", 384, ""),
}
DOWNLOADS = {
    "qa": ("squad-verifier", "distilbert/distilbert-base-cased-distilled-squad"),
    "keybert": ("keybert-encoder", "sentence-transformers/all-MiniLM-L6-v2"),
    "zero": ("zero-shot", "Qwen/Qwen2.5-0.5B-Instruct"),
    "bertscore": ("bertscore", "distilbert/distilbert-base-uncased"),
}


def configured_path(variable: str, default: str | Path) -> Path:
    path = Path(os.getenv(variable, str(default))).expanduser()
    return path if path.is_absolute() else ROOT / path


def model_path(key: str) -> Path:
    folder = configured_path("STUDY_MODEL_DIR", "models")
    if key in TASKS:
        return folder / TASKS[key][0]
    if key == "zero":
        return configured_path("STUDY_LLM_PATH", folder / DOWNLOADS[key][0])
    if key == "qa":
        return configured_path("STUDY_QA_PATH", folder / DOWNLOADS[key][0])
    return folder / DOWNLOADS[key][0]


def checkpoint_metadata(path: Path) -> dict:
    try:
        metadata = json.loads((path / "study_checkpoint.json").read_text(encoding="utf-8"))
        return metadata if isinstance(metadata, dict) else {}
    except (OSError, ValueError):
        return {}


def model_status(key: str) -> tuple[bool, str]:
    if key in {"lead", "textrank", "lexical", "cloze"}:
        return True, "Ready"
    if key in {"entities", "nouns"}:
        from importlib.util import find_spec

        available = find_spec("en_core_web_sm") is not None
        return available, "Ready" if available else "Install the spaCy English model."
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
    if key == "keybert" and find_spec("keybert") is None:
        return False, "Install KeyBERT from the machine-learning requirements."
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
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        self.causal = key == "zero"
        self.key, self.device = key, device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        loader = AutoModelForCausalLM if self.causal else AutoModelForSeq2SeqLM
        if self.causal:
            dtype = torch.float16 if device == "cuda" else "auto"
            self.model = loader.from_pretrained(path, local_files_only=True, torch_dtype=dtype).to(device).eval()
            if not self.tokenizer.chat_template:
                raise ValueError("The instruction model needs a tokenizer chat template.")
            self.max_new = 128
            supported = getattr(self.model.config, "max_position_embeddings", 2048)
            self.limit = min(limit or 2048, supported - self.max_new)
            self.prefix = ""
        else:
            self.model = loader.from_pretrained(path, local_files_only=True).to(device).eval()
            _, _, architecture, maximum, self.prefix = TASKS[key]
            if self.model.config.model_type != architecture:
                raise ValueError(f"Expected a {architecture} checkpoint for {key}.")
            trained_limit = checkpoint_metadata(path).get("max_input", maximum)
            self.limit = min(limit or maximum, maximum, trained_limit)
            self.max_new = 64 if key == "questions" else 112

    def _prompt(self, text: str) -> str:
        if not self.causal:
            return self.prefix + text
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": "Write a concise academic summary of the supplied passage. "
              "Use only the passage as evidence. Preserve key facts and uncertainty. Output the summary only."},
             {"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True,
        )

    def fits(self, text: str) -> bool:
        return len(self.tokenizer.encode(self._prompt(text), add_special_tokens=not self.causal,
                                         verbose=False)) <= self.limit

    def generate(self, text: str) -> str:
        import torch

        inputs = self.tokenizer(self._prompt(text), add_special_tokens=not self.causal,
                                return_token_type_ids=False, return_tensors="pt", verbose=False).to(self.device)
        length = inputs.input_ids.shape[-1]
        if length > self.limit:
            raise ValueError(f"The input is {length} tokens for a {self.limit}-token budget.")
        generation = {"max_new_tokens": self.max_new, "do_sample": False,
                      "num_beams": 1 if self.causal else 2}
        if self.causal:
            pad = self.tokenizer.pad_token_id
            generation["pad_token_id"] = self.tokenizer.eos_token_id if pad is None else pad
        with torch.inference_mode():
            output = self.model.generate(**inputs, **generation)
        tokens = output[0, length:] if self.causal else output[0]
        return self.tokenizer.decode(tokens, skip_special_tokens=True).strip()


def require_model(key: str) -> Path:
    available, status = model_status(key)
    if not available:
        raise RuntimeError(status)
    return model_path(key)


def load_generator(key: str, device: str | None = None) -> Generator:
    return Generator(key, require_model(key), device or device_name())


@lru_cache(maxsize=1)
def load_keybert():
    path = require_model("keybert")
    from keybert import KeyBERT
    from sentence_transformers import SentenceTransformer

    return KeyBERT(model=SentenceTransformer(str(path), device="cpu", local_files_only=True))


def load_qa(key: str = "qa", device: str | None = None):
    path = require_model(key)
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer, pipeline

    active_device = device or device_name()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(path, local_files_only=True).eval()
    return pipeline("question-answering", model=model, tokenizer=tokenizer,
                    device=0 if active_device == "cuda" else -1)
