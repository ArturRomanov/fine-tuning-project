# Fine-Tuning Project - PyTorch + Hugging Face + LoRA

A simple example of fine-tuning of a Large Language Model, LLM, with **Hugging Face**, **PyTorch**, **PEFT (LoRA)**.
The example uses a configuration file for fine-tuning and **UV** for the dependency management.

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [ToT](#tot)
4. [Prerequisites](#prerequisites)
5. [Running with scripts](#running-with-scripts)

## Overview

This repository contains a **self‑contained, multi‑part pipeline** for:

* **Pre‑processing** a QA‑style dataset (tokenisation, length filtering, disk caching).
* **Fine‑tuning** a causal language model (e.g., Mistral, Mixtral, etc.) with **PEFT LoRA** adapters.
* **Generating (part of Evaluation)** model answers for the test set, persisting intermediate CSVs.
* **Evaluating** those answers with a **dual‑approach**:
  * Simple **string‑based parsing** for answers that follow the `"Answer: letter"` format.
  * **LLM‑based evaluation** using an Ollama‑hosted model (via `langchain‑ollama`).

All heavy objects—tokeniser, base model, LoRA‑wrapped model, and evaluation LLM—are managed by **thread‑safe singleton providers** (`TokenizerProvider`, `LLMProvider`, `EvaluationLLMProvider`). Therefore, only one instance should be loaded per process which enables clean resets between parts of the pipeline.

## Architecture

The following is the overall architecture for the Fine-Tuning Project.

```mermaid
flowchart LR
A[Preprocessing] --> B[Fine-Tuning] --> C[Evaluation]
```

The following is the architecture for the evaluation part for the Fine-Tuning Project.

```mermaid
flowchart LR
A[Generate Test Answers] --> B[String-Based Evaluation] --> C[LLM Evaluation] --> D[Accuracy Report]
```
## ToT

The objective of the Fine-Tuning project was to fine-tune an LLM to provide completions in a Tree of Thoughts (ToT) style before providing answers. Therefore, this Fine-Tuning project is specific to train/validation/test datasets, for example, due to its preprocessing and evaluation techniques.
Even though this Fine-Tuning project is ToT specific, the project could be better generalized through the use of the config.yaml file.

## Prerequisites

Python (3.12), Ollama and UV are required to run the project.

Furthermore, the project requires csv files for **train dataset**, **validation dataset** and **test dataset** and according specification of their paths in the config.yaml file. 

The train, validation and test files should include questions with A, B, C, D options, `enhanced_question`, like those in the [MMLU dataset](https://huggingface.co/datasets/cais/mmlu).

The train and validation files should also include correspondingly generated answers, `generated_answer`, for the questions in the appropriate style, for example, using a teacher Large Language Model.

The test file should also include `letter_answer`, A, B, C, or D for the answers.

The project also requires .env file which specifies `HUGGING_FACE_SECRET`.

## Running with scripts

Clone the repository and perform the [prerequisites](#prerequisites).

Preprocessing could be performed using the following command.

```bash
uv run -m scripts.preprocessing
```

Fine-tuning could be performed using the following command.

```bash
uv run -m scripts.finetuning
```

Evaluation could be performed using the following command.

```bash
uv run -m scripts.evaluation
```