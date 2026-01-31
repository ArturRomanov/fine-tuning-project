import logging
import argparse
import yaml
import pathlib
from dotenv import load_dotenv
from src.llm_finetune.evaluation.evaluation import evaluate

load_dotenv()

logging.basicConfig(level=logging.INFO)

def load_cfg(cfg_path: pathlib.Path) -> dict:
    """Load a yaml configuration file and return a plain-dict."""
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the Large Language Model"
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=pathlib.Path("configs/config.yaml"),
        help="Path to the yaml configuration file (default: configs/config.yaml)",
    )
    args = parser.parse_args()
    cfg = load_cfg(args.config)
    evaluate(
        llm_name=cfg["evaluate"]["evaluate_llm_name"],  
        tokenizer_name=cfg["evaluate"]["evaluate_tokenizer_name"],
        tokenizer_max_length=cfg["tokenizer"]["max_length"],
        tokenizer_truncation=cfg["tokenizer"]["truncation"],
        test_csv_dataset_path=cfg["evaluate"]["test_csv_dataset_path"],
        test_data_for_evaluation_folder_name=cfg["evaluate"]["test_data_for_evaluation_folder_name"]
        )

if __name__ == "__main__":
    main()