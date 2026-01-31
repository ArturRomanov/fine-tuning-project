import logging
import pandas as pd
from src.llm_finetune.tokenizers.tokenizer import TokenizerProvider
from src.llm_finetune.models.llm import LLMProvider
from src.llm_finetune.models.evaluation_llm import EvaluationLLMProvider
from src.llm_finetune.evaluation.core.evaluate import (
    create_evaluation_columns,
    create_data_for_tuning_folder_address,
    create_folder_for_data_for_tuning,
    check_and_load_generated_answers_to_continue, 
    generate_and_check_answers, 
    string_answer_evaluate, 
    llm_answer_evaluate, 
    evaluate_accuracy
)

logger = logging.getLogger(__name__)

def evaluate(
        llm_name: str,  
        tokenizer_name: str, 
        tokenizer_max_length: int, 
        tokenizer_truncation: bool,
        test_csv_dataset_path: str,
        test_data_for_evaluation_folder_name: str,
        ):
    TokenizerProvider.configure_provider(
        tokenizer_name=tokenizer_name,
        tokenizer_max_length=tokenizer_max_length,
        tokenizer_truncation=tokenizer_truncation
        )
    pad_token_id = TokenizerProvider.get_pad_token_id()
    LLMProvider.configure_provider(
        llm_name=llm_name, 
        pad_token_id=pad_token_id, 
        )
    
    model = LLMProvider.get_llm()
    tokenizer = TokenizerProvider.get_tokenizer()

    test_dataset = pd.read_csv(test_csv_dataset_path)
    test_dataset = create_evaluation_columns(test_dataset)
    
    test_data_for_evaluation_folder_address = create_data_for_tuning_folder_address(test_data_for_evaluation_folder_name)
    create_folder_for_data_for_tuning(test_data_for_evaluation_folder_name, test_data_for_evaluation_folder_address)
    test_dataset_for_generated_answers, test_dataset_for_generated_answers_version, test_generated_answers_count, test_total_dataset_rows = check_and_load_generated_answers_to_continue(test_dataset, test_data_for_evaluation_folder_name, test_data_for_evaluation_folder_address)
    generate_and_check_answers(test_data_for_evaluation_folder_address, test_dataset_for_generated_answers, test_dataset_for_generated_answers_version, test_generated_answers_count, test_total_dataset_rows, model, tokenizer)

    LLMProvider.reset()
    TokenizerProvider.reset()

    test_dataset_for_string_answer_evaluation, test_dataset_for_string_answer_evaluation_version, test_dataset_for_string_answer_evaluation_count, test_dataset_for_string_answer_evaluation_rows = check_and_load_generated_answers_to_continue(test_dataset, test_data_for_evaluation_folder_name, test_data_for_evaluation_folder_address)
    test_dataset_for_string_answer_evaluation_name = f"test_dataset_{test_dataset_for_string_answer_evaluation_version}_{test_dataset_for_string_answer_evaluation_count}_{test_dataset_for_string_answer_evaluation_rows}"
    test_dataset_for_llm_answer_evaluation_name = string_answer_evaluate(test_data_for_evaluation_folder_address, test_dataset_for_string_answer_evaluation_name, test_dataset_for_string_answer_evaluation)

    llm_evaluator = EvaluationLLMProvider.get_llm_model()

    test_dataset_path_for_llm_answer_evaluation_csv = f"{test_data_for_evaluation_folder_name}/{test_dataset_for_llm_answer_evaluation_name}.csv"
    test_dataset_for_llm_answer_evaluation = pd.read_csv(test_dataset_path_for_llm_answer_evaluation_csv)
    test_dataset_for_answer_evaluation_name = llm_answer_evaluate(test_data_for_evaluation_folder_address, test_dataset_for_llm_answer_evaluation_name, test_dataset_for_llm_answer_evaluation, llm_evaluator)
    
    EvaluationLLMProvider.reset()
    
    test_dataset_path_for_answer_evaluation_csv = f"{test_data_for_evaluation_folder_name}/{test_dataset_for_answer_evaluation_name}.csv"
    test_dataset_for_answer_evaluation = pd.read_csv(test_dataset_path_for_answer_evaluation_csv)
    test_dataset_accuracy = evaluate_accuracy(test_dataset_path_for_answer_evaluation_csv, test_dataset_for_answer_evaluation, "answer_evaluation")
    logger.info(f"Test dataset accuracy is {test_dataset_accuracy}")