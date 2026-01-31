import logging
from datasets import load_dataset
from src.llm_finetune.tokenizers.tokenizer import TokenizerProvider

logger = logging.getLogger(__name__)

def prepare_data_for_tuning(record):
    element_before_ask = "The question is: "
    element_after_ask = "What is the answer and the answer letter?"
    generated_answer_for_tuning = "<s>" + "[INST] " + element_before_ask + record["enhanced_question"] + "\n" + element_after_ask + " [/INST] " + record["generated_answer"] + "</s>"
    prepared_data_for_tuning = TokenizerProvider.tokenize(generated_answer_for_tuning)
    prepared_data_for_tuning["labels"] = prepared_data_for_tuning["input_ids"].copy()
    return prepared_data_for_tuning

def adjust_prepared_dataset(record, tokens_max_length):
    return len(record["input_ids"]) <= tokens_max_length

def preprocess( 
        tokenizer_name: str, 
        tokenizer_max_length: int, 
        tokenizer_truncation: bool,
        raw_dataset_type: str,
        raw_train_path: str,
        raw_validation_path: str,
        preprocessed_train_directory_path: str,
        preprocessed_validation_directory_path: str,
        tokens_max_length: int,
        ):
    logger.info("Preprocessing has started")
    TokenizerProvider.configure_provider(
        tokenizer_name=tokenizer_name,
        tokenizer_max_length=tokenizer_max_length,
        tokenizer_truncation=tokenizer_truncation
        )
    train_dataset_final = load_dataset(raw_dataset_type, data_files=raw_train_path)
    validation_dataset_final = load_dataset(raw_dataset_type, data_files=raw_validation_path)
    logger.info("Train and Validation raw data was loaded")
    prepared_train_dataset = train_dataset_final.map(prepare_data_for_tuning)
    prepared_validation_dataset = validation_dataset_final.map(prepare_data_for_tuning)
    logger.info("Train and Validation data was preprocessed and tokenized")
    prepared_train_dataset_final = prepared_train_dataset.filter(adjust_prepared_dataset, fn_kwargs={"tokens_max_length": tokens_max_length})
    prepared_validation_dataset_final = prepared_validation_dataset.filter(adjust_prepared_dataset, fn_kwargs={"tokens_max_length": tokens_max_length})
    logger.info("Train and Validation data was filtered for length")
    prepared_train_dataset_final.save_to_disk(preprocessed_train_directory_path)
    prepared_validation_dataset_final.save_to_disk(preprocessed_validation_directory_path)
    TokenizerProvider.reset()
    logger.info("Train and Validation data was saved")