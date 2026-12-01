"""Download the text encoder and prepare LLMRouterBench's cached 40/60 split."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/examples/routing_objectives_46.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    os.chdir(ROOT)
    from huggingface_hub import snapshot_download
    from utils.data import download_dataset
    snapshot_download(
        "sentence-transformers/all-MiniLM-L6-v2", local_dir=ROOT / "all-MiniLM-L6-v2",
        allow_patterns=["config.json", "modules.json", "sentence_bert_config.json",
                        "1_Pooling/config.json", "tokenizer*", "vocab.txt",
                        "special_tokens_map.json", "model.safetensors"],
    )
    base = json.loads((ROOT / "configs/benchmarks/llmrouterbench.json").read_text())
    base.update(config)
    train, test, models = download_dataset(base)
    print(f"Prepared: train={len(train)}, test={len(test)}, candidates={len(models)}")


if __name__ == "__main__":
    main()
