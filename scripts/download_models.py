"""Download model weights explicitly. Application inference uses local files only."""

import argparse

from src.models import DOWNLOADS, model_path
from src.records import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=DOWNLOADS)
    parser.add_argument("--revision", help="Pin a Hub revision for a single model.")
    args = parser.parse_args()
    if args.revision and len(args.models) != 1:
        parser.error("--revision applies to a single model")
    from huggingface_hub import HfApi, snapshot_download

    for key in args.models:
        _, repository = DOWNLOADS[key]
        path = model_path(key)
        info = HfApi().model_info(repository, revision=args.revision)
        print(f"Downloading {repository} at {info.sha} to {path}", flush=True)
        snapshot_download(repository, revision=info.sha, local_dir=path, max_workers=2,
                          allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "*.safetensors", "*.md"],
                          ignore_patterns=["onnx/*", "openvino/*", "tf_model*", "flax_model*",
                                           "pytorch_model*"])
        write_json(path / "study_download.json", {"repository": repository, "revision": info.sha})


if __name__ == "__main__":
    main()
