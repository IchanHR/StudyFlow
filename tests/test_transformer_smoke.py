"""Exercise actual Trainer and checkpoint loading with disposable tiny test weights."""

import sys
from types import SimpleNamespace

import pytest

from src.models import ROOT, Generator, checkpoint_metadata
from src.records import write_jsonl
from training.runner import train


def test_t5_training_export_and_local_generation(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    pytest.importorskip("datasets")
    transformers = pytest.importorskip("transformers")
    from huggingface_hub import HfApi
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing

    vocabulary = {"<pad>": 0, "</s>": 1, "<unk>": 2, "summary": 3, "training": 4}
    backend = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    tokenizer = transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", eos_token="</s>", unk_token="<unk>")
    configuration = transformers.T5Config(
        vocab_size=len(tokenizer), d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2,
        decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
    )
    source = (ROOT / "fixtures" / "study_sample.txt").read_text(encoding="utf-8").split("\n\n")
    data, output, work = [tmp_path / name for name in ("data", "export", "work")]
    for split, text in zip(("train", "validation"), source):
        write_jsonl(data / f"{split}.jsonl", [{"id": split, "source": text,
                                               "reference": text.split(". ")[0] + "."}])
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with monkeypatch.context() as patch:
            patch.setenv("STUDY_DEVICE", "cpu")
            patch.setattr(sys, "argv", ["train_t5_summary", "--data", str(data), "--output", str(output),
                                        "--work-dir", str(work), "--max-steps", "1", "--max-input", "64"])
            patch.setattr(HfApi, "model_info", lambda *args, **kwargs: SimpleNamespace(sha="fixture"))
            patch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
            patch.setattr(transformers.AutoModelForSeq2SeqLM, "from_pretrained",
                          lambda *args, **kwargs: transformers.T5ForConditionalGeneration(configuration))
            train("t5")
        assert checkpoint_metadata(output)["trained_steps"] == 1
        generator = Generator("t5", output, "cpu")
        generator.max_new = 3
        assert generator.fits(source[0].split(". ")[0])
        assert isinstance(generator.generate("Gradient descent minimizes loss."), str)
    finally:
        torch.set_num_threads(threads)
