import logging
from typing import List
import transformers
from datasets import load_from_disk
from src.llm_finetune.tokenizers.tokenizer import TokenizerProvider
from src.llm_finetune.models.llm import LLMProvider
from src.llm_finetune.finetuning.helpers.lora import configure_lora

logger = logging.getLogger(__name__)

def train(
        llm_name: str, 
        use_cache: bool, 
        enable_gradient_checkpointing: bool, 
        tokenizer_name: str, 
        tokenizer_max_length: int, 
        tokenizer_truncation: bool,
        lora_alpha: int, 
        lora_dropout: float, 
        r: int, 
        bias: str, 
        task_type: str, 
        target_modules: List[str],
        preprocessed_train_directory_path: str,
        preprocessed_validation_directory_path: str,
        enable_masked_modelling: bool,
        warmup: int,
        output_directory_path: str,
        lr: float,
        checkpointing_for_gradient: bool,
        train_batch_size: int,
        validation_batch_size: int,
        steps_for_gradient_accumulation: int,
        checkpoint_fq: str,
        validation_fq: str,
        logging_directory_path: str,
        steps_for_logging: int,
        epochs: float,
        results_reader: str,
        type_for_learning_rate_scheduler: str,
        ):
    TokenizerProvider.configure_provider(
        tokenizer_name=tokenizer_name,
        tokenizer_max_length=tokenizer_max_length,
        tokenizer_truncation=tokenizer_truncation
        )
    pad_token_id = TokenizerProvider.get_pad_token_id()
    lora_settings = configure_lora(
        lora_alpha=lora_alpha, 
        lora_dropout=lora_dropout, 
        r=r, 
        bias=bias,
        task_type=task_type, 
        target_modules=target_modules
        )
    LLMProvider.configure_provider(
        llm_name=llm_name, 
        pad_token_id=pad_token_id, 
        use_cache=use_cache, 
        enable_gradient_checkpointing=enable_gradient_checkpointing,
        lora_settings=lora_settings
        )
    
    prepared_train_dataset = load_from_disk(preprocessed_train_directory_path)["train"]
    prepared_validation_dataset = load_from_disk(preprocessed_validation_directory_path)["train"]
    
    tuner = transformers.Trainer(
        data_collator = transformers.DataCollatorForLanguageModeling(
            TokenizerProvider.get_tokenizer(),
            mlm = enable_masked_modelling
        ),
        train_dataset = prepared_train_dataset,
        eval_dataset = prepared_validation_dataset,
        model = LLMProvider.get_llm(),
        args = transformers.TrainingArguments(
            warmup_steps = warmup,
            output_dir = output_directory_path,
            learning_rate = lr,
            gradient_checkpointing = checkpointing_for_gradient,
            per_device_train_batch_size = train_batch_size,
            per_device_eval_batch_size = validation_batch_size,
            gradient_accumulation_steps = steps_for_gradient_accumulation,
            save_strategy = checkpoint_fq,
            eval_strategy = validation_fq,
            logging_dir = logging_directory_path,
            logging_steps = steps_for_logging,
            num_train_epochs = epochs,
            report_to = results_reader,
            lr_scheduler_type = type_for_learning_rate_scheduler,
        )
    )

    tuner.train()

    tuner.save_model(output_directory_path)

    LLMProvider.reset()
    
    TokenizerProvider.reset()

    logger.info("Fine-tuning was performed")