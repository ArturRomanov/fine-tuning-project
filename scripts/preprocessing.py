import logging
import argparse
import yaml
import pathlib
from dotenv import load_dotenv
from src.llm_finetune.preprocessing.preprocessing import preprocess

load_dotenv()

logging.basicConfig(level=logging.INFO)

def load_cfg(cfg_path: pathlib.Path) -> dict:
    """Load a yaml configuration file and return a plain-dict."""
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pre-process raw text for LLM fine-tuning"
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=pathlib.Path("configs/config.yaml"),
        help="Path to the yaml configuration file (default: configs/config.yaml)",
    )
    args = parser.parse_args()
    cfg = load_cfg(args.config)
    preprocess(
        tokenizer_name=cfg["tokenizer"]["name"],
        tokenizer_max_length=cfg["tokenizer"]["max_length"],
        tokenizer_truncation=cfg["tokenizer"]["truncation"],
        raw_dataset_type=cfg["data"]["raw_dataset_type"],
        raw_train_path=cfg["data"]["raw_train_path"],
        raw_validation_path=cfg["data"]["raw_validation_path"],
        preprocessed_train_directory_path=cfg["data"]["preprocessed_train_directory_path"],
        preprocessed_validation_directory_path=cfg["data"]["preprocessed_validation_directory_path"],
        tokens_max_length=cfg["preprocess"]["tokens_max_length"],
        )

if __name__ == "__main__":
    main()