import os
import logging
import pandas as pd
import numpy as np
import re
from transformers import pipeline

logger = logging.getLogger(__name__)

def create_evaluation_columns(test_dataset):
    test_dataset.loc[:, "string_answer_evaluation"] = None
    test_dataset.loc[:, "llm_answer_check"] = None
    test_dataset.loc[:, "llm_answer_evaluation"] = None
    test_dataset.loc[:, "answer_evaluation"] = None
    return test_dataset

def create_data_for_tuning_folder_address(data_for_tuning_folder_name):
    current_path = os.getcwd()
    return current_path + "/" + data_for_tuning_folder_name

def create_folder_for_data_for_tuning(data_for_tuning_folder_name, data_for_tuning_folder_address):
    data_for_tuning_folder_is_present = os.path.exists(data_for_tuning_folder_address)
    
    if not data_for_tuning_folder_is_present:
        os.makedirs(data_for_tuning_folder_address)
        logger.info(f'Created {data_for_tuning_folder_name} folder')
    else:
        logger.info(f'{data_for_tuning_folder_name} folder is present')

def prompt_tot_evaluation(enhanced_question, generated_tot_answer, letter_answer, letter_answer_text):
    tot_evaluation_prompt = f'''
    The question is: {enhanced_question}
    The following text delimited by ####### is the answer to the question.

    #######
    {generated_tot_answer}
    #######

    Evaluate the text delimited by ####### which is the answer to the question and conclude if the answer provided at the bottom of the text delimited by ####### is {letter_answer} and/or {letter_answer_text}.
    If the answer provided at the bottom of the text delimited by ####### is {letter_answer} and/or {letter_answer_text}, output correct.
    Otherwise, if the answer provided at the bottom of the text delimited by ####### is not {letter_answer} and/or {letter_answer_text}, output incorrect.
    You must output only one word: correct or incorrect.
    '''
    logger.info(tot_evaluation_prompt)
    return tot_evaluation_prompt

def check_and_load_generated_answers_to_continue(initial_dataset, data_for_tuning_folder_name, data_for_tuning_folder_address):
    '''
    This function checks if there are any files with the generated answers in a folder and if so, loads intermediate files to continue generating answers or loads a completed file, 
    otherwise uses the intial dataset to start generating answers from the beginning
    '''
    files_for_tuning = os.listdir(data_for_tuning_folder_address)

    if len(files_for_tuning):
        def check_version_of_file(file):
            return int(file.split('_')[2])
        
        files_for_tuning.sort(key=check_version_of_file, reverse=True)

        logger.info(f"The following files were found in the {data_for_tuning_folder_name} folder. {files_for_tuning}")
        recent_file_for_tuning = files_for_tuning[0]
        logger.info(f"The most recent file in the {data_for_tuning_folder_name} folder is {recent_file_for_tuning}")
        recent_file_for_tuning_attributes = recent_file_for_tuning.split('_')

        recent_file_for_tuning_address = data_for_tuning_folder_address + '/' + recent_file_for_tuning

        dataset_for_generated_answers = pd.read_csv(recent_file_for_tuning_address)

        dataset_for_generated_answers_version = int(recent_file_for_tuning_attributes[2])
        generated_answers_count = int(recent_file_for_tuning_attributes[3])
        total_dataset_rows = int(recent_file_for_tuning_attributes[4].split('.')[0])
        
        if generated_answers_count < total_dataset_rows:
            logger.info(f"The {data_for_tuning_folder_name} folder has intermediate files with generated answers. Continue the generation of answers. The dataset version is {dataset_for_generated_answers_version}. The count of generated answers is {generated_answers_count}. The total count of rows is {total_dataset_rows}.")
        elif generated_answers_count == total_dataset_rows:
            logger.info(f"The {data_for_tuning_folder_name} folder has already generated answers. The dataset version is {dataset_for_generated_answers_version}. The count of generated answers is {generated_answers_count}. The total count of rows is {total_dataset_rows}.")
        return dataset_for_generated_answers, dataset_for_generated_answers_version, generated_answers_count, total_dataset_rows
    else:
        dataset_for_generated_answers = initial_dataset
        dataset_for_generated_answers_version = 0
        generated_answers_count = 0
        total_dataset_rows = len(dataset_for_generated_answers)
        logger.info(f"The {data_for_tuning_folder_name} folder does not have files with generated answers. Start the generation of answers from the beginning. The dataset version is {dataset_for_generated_answers_version}. The count of generated answers is {generated_answers_count}. The total count of rows is {total_dataset_rows}.")
        return dataset_for_generated_answers, dataset_for_generated_answers_version, generated_answers_count, total_dataset_rows

def generate_and_check_answers(data_for_tuning_folder_address, dataset_for_generated_answers, dataset_for_generated_answers_version, generated_answers_count, total_dataset_rows, combined_llm, tuning_tokenizer_for_llm):
    '''
    This function generates answers in the simple or ToT style to be used for evaluation, checks the answers for quality, saves the answers periodically with the intermediate versions
    '''
    if generated_answers_count < total_dataset_rows:
        generated_answers_count_updated = generated_answers_count
        dataset_for_generated_answers_version_updated = dataset_for_generated_answers_version
        save_dataset_count = 15
        for dataset_record in dataset_for_generated_answers.itertuples():

            if (dataset_record.generated_answer is None or
            dataset_record.generated_answer is np.nan or
            pd.isna(dataset_record.generated_answer) == True):
                retries_for_quality = 0
                max_retries_for_quality = 3
                while retries_for_quality < max_retries_for_quality:
                    element_before_ask = "The question is: "
                    element_after_ask = "What is the answer and the answer letter?"
                    enhanced_prompt_to_generate_answer = "<s>" + "[INST] " + element_before_ask + dataset_record.enhanced_question + "\n" + element_after_ask + " [/INST] "
                    generated_answer_type = "text-generation"
                    answer_generator = pipeline(model = combined_llm, 
                    tokenizer = tuning_tokenizer_for_llm, 
                    task = generated_answer_type,
                    device = "mps",
                    max_new_tokens = 5000
                    )
                    answer_first_index = 0
                    answer_second_index = "generated_text"
                    generated_answer_with_enhanced_prompt = answer_generator(enhanced_prompt_to_generate_answer)[answer_first_index][answer_second_index]
                    logger.info(generated_answer_with_enhanced_prompt)
                    enhanced_prompt_to_generate_answer_part = enhanced_prompt_to_generate_answer[(len(enhanced_prompt_to_generate_answer)-50):len(enhanced_prompt_to_generate_answer)]
                    logger.info(enhanced_prompt_to_generate_answer_part)
                    generated_answer = generated_answer_with_enhanced_prompt.split(enhanced_prompt_to_generate_answer_part)[1]
                    logger.info(generated_answer)
                    if (("1.1" in generated_answer and 
                    "1.2" in generated_answer and 
                    "2.1" in generated_answer and 
                    "2.2" in generated_answer and 
                    "3.1" in generated_answer and 
                    "3.2" in generated_answer) and 
                    (f"Answer: A" in generated_answer or
                        f"Answer: B" in generated_answer or 
                        f"Answer: C" in generated_answer or  
                        f"Answer: D" in generated_answer or
                        f"answer: A" in generated_answer or
                        f"answer: B" in generated_answer or
                        f"answer: C" in generated_answer or
                        f"answer: D" in generated_answer or
                        f"Answer is A" in generated_answer or
                        f"Answer is B" in generated_answer or
                        f"Answer is C" in generated_answer or
                        f"Answer is D" in generated_answer or
                        f"answer is A" in generated_answer or
                        f"answer is B" in generated_answer or
                        f"answer is C" in generated_answer or
                        f"answer is D" in generated_answer or
                        f"Answer is: A" in generated_answer or
                        f"Answer is: B" in generated_answer or
                        f"Answer is: C" in generated_answer or
                        f"Answer is: D" in generated_answer or
                        f"answer is: A" in generated_answer or
                        f"answer is: B" in generated_answer or
                        f"answer is: C" in generated_answer or
                        f"answer is: D" in generated_answer)):
                        retries_for_quality = max_retries_for_quality
                    retries_for_quality += 1
                dataset_for_generated_answers.loc[dataset_for_generated_answers['id'] == dataset_record.id, "generated_answer"] = generated_answer
                generated_answers_count_updated += 1
                logger.info(f"The generated answer for {dataset_record.id} was generated with quality check and {retries_for_quality} retries")
                if (generated_answers_count_updated % save_dataset_count == 0) or (generated_answers_count_updated == total_dataset_rows):
                    dataset_for_generated_answers_version_updated += 1
                    dataset_for_generated_answers_address = data_for_tuning_folder_address + '/' + f'test_dataset_{dataset_for_generated_answers_version_updated}_{generated_answers_count_updated}_{total_dataset_rows}.csv'
                    dataset_for_generated_answers.to_csv(dataset_for_generated_answers_address, index=False)
                    logger.info(f"The dataset for generated answers was saved for the version {dataset_for_generated_answers_version_updated}. The count of generated answers is {generated_answers_count_updated}. The count of total rows is {total_dataset_rows}")
            else:
                logger.info(f"The generated answer for id {dataset_record.id} was already generated")
    elif generated_answers_count == total_dataset_rows:
        logger.info("The generated answers were already generated for the dataset")

def string_answer_evaluate(data_for_tuning_folder_address, dataset_for_string_answer_evaluation_name, dataset_for_string_answer_evaluation, extract_first_answer=True):
    '''
    This function evaluates generated answers for the correct answer based on the string pattern of answers where 1 is correct answer and 0 is incorrect answer
    '''
    for dataset_record in dataset_for_string_answer_evaluation.itertuples():
        if (dataset_record.string_answer_evaluation is None or
        dataset_record.string_answer_evaluation is np.nan or
        pd.isna(dataset_record.string_answer_evaluation) == True):
            if extract_first_answer:
                logger.info(f"Extract first answer is used for id {dataset_record.id}")
                string_answer_to_extract = re.compile("(Answer: |answer: |Answer is |answer is |Answer is: |answer is: )[A-D]")
                string_answer_check = string_answer_to_extract.search(dataset_record.generated_answer)
                if string_answer_check is not None:
                    logger.info(f"String answer check for id {dataset_record.id} is {string_answer_check}")
                    string_answer_indices = string_answer_check.span()
                    generated_answer = dataset_record.generated_answer[0:string_answer_indices[1]]
                else:
                    generated_answer = dataset_record.generated_answer
            else:
                generated_answer = dataset_record.generated_answer

            logger.info(f"The generated answer to be checked for id {dataset_record.id} is {generated_answer}")

            if (f"Answer: {dataset_record.letter_answer}" in generated_answer or
                f"answer: {dataset_record.letter_answer}" in generated_answer or
                f"Answer is {dataset_record.letter_answer}" in generated_answer or
                f"answer is {dataset_record.letter_answer}" in generated_answer or
                f"Answer is: {dataset_record.letter_answer}" in generated_answer or
                f"answer is: {dataset_record.letter_answer}" in generated_answer):
                dataset_for_string_answer_evaluation.loc[dataset_for_string_answer_evaluation['id'] == dataset_record.id, "string_answer_evaluation"] = 1
                dataset_for_string_answer_evaluation.loc[dataset_for_string_answer_evaluation['id'] == dataset_record.id, "answer_evaluation"] = 1
            elif (f"Answer: A" in generated_answer or
                f"Answer: B" in generated_answer or 
                f"Answer: C" in generated_answer or  
                f"Answer: D" in generated_answer or
                f"answer: A" in generated_answer or
                f"answer: B" in generated_answer or
                f"answer: C" in generated_answer or
                f"answer: D" in generated_answer or
                f"Answer is A" in generated_answer or
                f"Answer is B" in generated_answer or
                f"Answer is C" in generated_answer or
                f"Answer is D" in generated_answer or
                f"answer is A" in generated_answer or
                f"answer is B" in generated_answer or
                f"answer is C" in generated_answer or
                f"answer is D" in generated_answer or
                f"Answer is: A" in generated_answer or
                f"Answer is: B" in generated_answer or
                f"Answer is: C" in generated_answer or
                f"Answer is: D" in generated_answer or
                f"answer is: A" in generated_answer or
                f"answer is: B" in generated_answer or
                f"answer is: C" in generated_answer or
                f"answer is: D" in generated_answer):
                dataset_for_string_answer_evaluation.loc[dataset_for_string_answer_evaluation['id'] == dataset_record.id, "string_answer_evaluation"] = 0
                dataset_for_string_answer_evaluation.loc[dataset_for_string_answer_evaluation['id'] == dataset_record.id, "answer_evaluation"] = 0
            else:
                dataset_for_string_answer_evaluation.loc[dataset_for_string_answer_evaluation['id'] == dataset_record.id, "string_answer_evaluation"] = None
        else:
            logger.info(f"The string answer evaluation for id {dataset_record.id} was already generated")
    if extract_first_answer:
        dataset_for_string_answer_evaluation_address = data_for_tuning_folder_address + '/' + f'{dataset_for_string_answer_evaluation_name}_string_answer_evaluated_extracted.csv'
    else:
        dataset_for_string_answer_evaluation_address = data_for_tuning_folder_address + '/' + f'{dataset_for_string_answer_evaluation_name}_string_answer_evaluated.csv'
    dataset_for_string_answer_evaluation.to_csv(dataset_for_string_answer_evaluation_address, index=False)
    if extract_first_answer:
        evaluated_string_test_dataset_name = f"{dataset_for_string_answer_evaluation_name}_string_answer_evaluated_extracted"
        logger.info(f"The dataset for string answer evaluation was saved to {evaluated_string_test_dataset_name}.csv")
        return evaluated_string_test_dataset_name
    else:
        evaluated_string_test_dataset_name = f"{dataset_for_string_answer_evaluation_name}_string_answer_evaluated"
        logger.info(f"The dataset for string answer evaluation was saved to {evaluated_string_test_dataset_name}.csv")
        return evaluated_string_test_dataset_name

def llm_answer_evaluate(data_for_tuning_folder_address, dataset_for_llm_answer_evaluation_name, dataset_for_llm_answer_evaluation, answer_generator_llm):
    '''
    This fuction evaluates generated answers for the correct answer based on the Large Language Model which could not be evaluated with pattern of string answers 
    where 1 is correct answer and 0 is incorrect answer
    '''
    for dataset_record in dataset_for_llm_answer_evaluation.itertuples():
        if (dataset_record.string_answer_evaluation is None or
        dataset_record.string_answer_evaluation is np.nan or
        pd.isna(dataset_record.string_answer_evaluation) == True):
            if dataset_record.letter_answer == "A":
                letter_answer_text = dataset_record.first_choice
            elif dataset_record.letter_answer == "B":
                letter_answer_text = dataset_record.second_choice
            elif dataset_record.letter_answer == "C":
                letter_answer_text = dataset_record.third_choice
            elif dataset_record.letter_answer == "D":
                letter_answer_text = dataset_record.fourth_choice

            prompt_to_evaluate_answer = prompt_tot_evaluation(dataset_record.enhanced_question, dataset_record.generated_answer, dataset_record.letter_answer, letter_answer_text)

            llm_checked_answer = answer_generator_llm.invoke(prompt_to_evaluate_answer)
            logger.info(llm_checked_answer)
            dataset_for_llm_answer_evaluation.loc[dataset_for_llm_answer_evaluation['id'] == dataset_record.id, "llm_answer_check"] = llm_checked_answer
            if "correct" in llm_checked_answer.lower() and "incorrect" not in llm_checked_answer.lower() and "not correct" not in llm_checked_answer.lower():
                llm_evaluated_answer = 1
            else:
                llm_evaluated_answer = 0
            dataset_for_llm_answer_evaluation.loc[dataset_for_llm_answer_evaluation['id'] == dataset_record.id, "llm_answer_evaluation"] = llm_evaluated_answer
            dataset_for_llm_answer_evaluation.loc[dataset_for_llm_answer_evaluation['id'] == dataset_record.id, "answer_evaluation"] = llm_evaluated_answer
        else:
            logger.info(f"The string answer evaluation for id {dataset_record.id} was generated")
    evaluated_llm_test_dataset_name = f'{dataset_for_llm_answer_evaluation_name}_answer_evaluated'
    dataset_for_llm_answer_evaluation_address = data_for_tuning_folder_address + '/' + f'{evaluated_llm_test_dataset_name}.csv'
    dataset_for_llm_answer_evaluation.to_csv(dataset_for_llm_answer_evaluation_address, index=False)
    logger.info(f"The dataset for llm answer evaluation was saved to {evaluated_llm_test_dataset_name}.csv")
    return evaluated_llm_test_dataset_name

def evaluate_accuracy(dataset_path_for_answer_evaluation, dataset_to_evaluate, column_to_evaluate):
    '''
    This function evaluates the accuracy of results in a particular column in a dataset
    '''
    dataset_to_evaluate_column_ones = dataset_to_evaluate[f'{column_to_evaluate}'].sum()
    dataset_to_evaluate_column_numbers = dataset_to_evaluate[f'{column_to_evaluate}'].count()
    dataset_column_accuracy = dataset_to_evaluate_column_ones / dataset_to_evaluate_column_numbers
    logger.info(f'The dataset to evaluate column ones of {column_to_evaluate} in {dataset_path_for_answer_evaluation} is {dataset_to_evaluate_column_ones}')
    logger.info(f'The dataset to evaluate column numbers of {column_to_evaluate} in {dataset_path_for_answer_evaluation} is {dataset_to_evaluate_column_numbers}')
    logger.info(f'The dataset column accuracy of {column_to_evaluate} in {dataset_path_for_answer_evaluation} is {dataset_column_accuracy}')
    return dataset_column_accuracy