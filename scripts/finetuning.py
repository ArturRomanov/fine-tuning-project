import logging
import argparse
import yaml
import pathlib
from dotenv import load_dotenv
from src.llm_finetune.finetuning.trainer import train

load_dotenv()

logging.basicConfig(level=logging.INFO)

def load_cfg(cfg_path: pathlib.Path) -> dict:
    """Load a yaml configuration file and return a plain-dict."""
    with cfg_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune the Large Language Model"
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=pathlib.Path("configs/config.yaml"),
        help="Path to the yaml configuration file (default: configs/config.yaml)",
    )
    args = parser.parse_args()
    cfg = load_cfg(args.config)
    logging_directory_path = ''.join(cfg["trainer"]["logging_directory_path_list"])
    train(
        llm_name=cfg["llm"]["name"], 
        use_cache=cfg["llm"]["use_cache"], 
        enable_gradient_checkpointing=cfg["llm"]["enable_gradient_checkpointing"],
        tokenizer_name=cfg["tokenizer"]["name"],
        tokenizer_max_length=cfg["tokenizer"]["max_length"],
        tokenizer_truncation=cfg["tokenizer"]["truncation"],
        preprocessed_train_directory_path=cfg["data"]["preprocessed_train_directory_path"],
        preprocessed_validation_directory_path=cfg["data"]["preprocessed_validation_directory_path"], 
        lora_alpha=cfg["lora"]["lora_alpha"], 
        lora_dropout=cfg["lora"]["lora_dropout"], 
        r=cfg["lora"]["r"], 
        bias=cfg["lora"]["bias"], 
        task_type=cfg["lora"]["task_type"], 
        target_modules=cfg["lora"]["target_modules"],
        enable_masked_modelling=cfg["trainer"]["enable_masked_modelling"],
        warmup=cfg["trainer"]["warmup"],
        output_directory_path=cfg["trainer"]["output_directory_path"],
        lr=cfg["trainer"]["lr"],
        checkpointing_for_gradient=cfg["trainer"]["checkpointing_for_gradient"],
        train_batch_size=cfg["trainer"]["train_batch_size"],
        validation_batch_size=cfg["trainer"]["validation_batch_size"],
        steps_for_gradient_accumulation=cfg["trainer"]["steps_for_gradient_accumulation"],
        checkpoint_fq=cfg["trainer"]["checkpoint_fq"],
        validation_fq=cfg["trainer"]["validation_fq"],
        logging_directory_path=logging_directory_path,
        steps_for_logging=cfg["trainer"]["steps_for_logging"],
        epochs=cfg["trainer"]["epochs"],
        results_reader=cfg["trainer"]["results_reader"],
        type_for_learning_rate_scheduler=cfg["trainer"]["type_for_learning_rate_scheduler"],
        )

if __name__ == "__main__":
    main()