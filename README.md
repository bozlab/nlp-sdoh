# LLM-based SDoH Extraction for Clinical Trial Participants

This repository provides computational methods to explore trends in social determinants of health (SDoH) prevalence among a cohort of patients, overall and within demographic and clinical subpopulations. In particular, our research focuses on the impact of SDoH among patients enrolled in clinical trials, but the code is generalizable for any input patient cohort. The repository contains all code to run our LLM-based SDoH extraction pipeline on unstructured text of patient clinical notes, and additional analysis code to compute SDoH prevalence across the input cohort. Explore the sections below to set up and run the provided code:

1. [Environment Set-up](#environment-set-up)
2. [Input Data Format](#input-data-format)
3. [LLM-based SDoH Extraction](#llm-based-sdoh-extraction)
4. [SDoH Prevalence Analysis](#sdoh-prevalence-analysis)

## Environment Set-up

### Software Dependencies

This code was developed using Python 3.13.1. All software dependencies for the SDoH extraction pipeline and prevalence calculations are provided in `requirements.txt`. Users can create a python virtual environment based on these package dependencies using the following commands:

    python3 -m venv ./env

    source env/bin/activate

    pip install -r requirements.txt

### LLM model weights

In our work, we benchmarked the performance of four, pre-trained LLMs in the SDoH extraction task and found Gemma3-27B to be the best performing model. This code was desgined to run all pre-trained LLMs locally (i.e. not on any server-based API) in order to protect patient PHI contained in the clinical notes provided to the models for inference. Users will need to download these model weights before performing SDoH extraction. We suggest using HuggingFace and the pre-trained models supported in this code can be accessed using the links below:

1. [Meta Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)
2. [Meta Llama 3.1 70B Instruct](https://huggingface.co/meta-llama/Llama-3.1-70B-Instruct)
3. [Google MedGemma 27B text-it](https://huggingface.co/google/medgemma-27b-text-it)
4. [Google Gemma3 27B it](https://huggingface.co/google/gemma-3-27b-it)

To download model weights for any/all of the models above, run the following commands. Note that [model_name] should be replaced with the model name as it exactly appears on its HuggingFace page (ex: MedGemma's model name is google/medgemma-27b-text-it) and [local_model_path] should specify where the model weights will be saved on your local machine.

    huggingface-cli login

    huggingface-cli download [model_name] --local-dir [local_model_path]

    huggingface-cli logout

Once all model weights have been downloaded, specify the local model paths in `sdoh_extraction/config/model_path_config.json`

## Input Data Format

The input data structure for this pipeline is a CSV file that contains one row per unique text record. The input CSV should have, at minimum, the following columns:
- `Patient_ID`: to denote unique patients within the text dataset
- `Note_ID`: to denote unique notes within the text dataset
- `Note_Type`: to denote the clinical note type (ex: Progress Note, Nursing Note, etc.)
- `raw_text`: containing the raw text of each clinical note

If the LLM-based SDoH predictions will be compared to a ground-truth label set, then the following columns should also be present:
- `label`: a comma-separated list of SDoH variable found to be present within the note text (ex: PARENTAL, HOUSING)
- `label_verbose`: a comma-separated list of all SDoH variables and whether they are adverse, non-adverse, or notPresent in the note text (ex: PARENTAL:notPresent, HOUSING:adverse, SOCIAL_SUPPORT:non-adverse, etc.)

Please see `example_synthetic_data/example_data_raw_notes.csv` for a basic example. All example notes are entirely synthetic and do not contain any real patient PHI.

## LLM-based SDoH Extraction Pipeline

### Text Preprocessing

To improve model performance, we developed a text preprocessing pipeline that filters notes based on relevant note types, filters for relevant sections within notes, then writes the preprocessed note text into an output CSV. Users should first review and update `sdoh_extraction/config/note_types.xlsx` to reflect note types encountered in their own institutional clinical note structure. Users should also review and update `sdoh_extraction/config/custom_sections.json` according to common clinical note headers within their institution and whether or not they would like them retained or excluded during section filtering. Example config files provided were generated based on clinical note conventions at Emory University's Winship Cancer Institute.

To run the preprocessing code, simply run:

    cd sdoh_extraction
    python preprocessing.py --input_path ../example_synthetic_data/example_data_raw_notes.csv --output_path ../example_synthetic_data/example_data_processed.csv

or to optionally split each note into unique sentences (reccomended):
    
    cd sdoh_extraction
    python preprocessing.py --input_path ../example_synthetic_data/example_data_raw_notes.csv --split_note_sentence_wise --output_path ../example_synthetic_data/example_data_processed.csv

### SDoH Extraction

The LLM-based SDoH extraction script takes an input CSV, which contains one row per unique clinical text record to evaluate (ex: one row per clinical note) and is expected to have a column "text" that contains the clinical note text to be evaluated. The script will format a zero-shot prompt according to user specifications, conduct SDoH annotation prompting for each note independently, then summarize the SDoH labels in a "Prediction" column in an output CSV. To conduct SDoH extraction, run

    cd sdoh_extraction
    python zero_few_shot_annotation.py --include_var_explanations --input_path ../example_synthetic_data/example_data_processed.csv --approach zero_binary --model gemma3-27B --output_path ../example_synthetic_data/example_data_labeled.csv

Please run `python sdoh_extraction/zero_few_shot_annotation.py -h` for more information on script argument options.

### Performance Evaluation

If comparing the LLM-derived SDoH labels to a ground-truth annotation set, users can use the provided evaluation code to compute overall performance across all target SDoH variables (macro-average F1-Score, micro-average F1-Score, micro-average Precision, and micro-average Recall), as well as per-variable performance metrics (F1-Score, Precision, Recall). For Task 1 (extraction of any mention of each SDoH), the script will compare the LLM-derived "Prediction" column to the ground-truth "label" column in the input csv. Both columns are expected to be a comma-separated list of SDoH variables that indicate presence of those variables in the clinical note. For Task 2 (extraction of adverse mentions of each SDoH), the "Prediction" column contains a comma-separated list of SDoH variables that the LLM identified as having an adverse mention in the corresponding note. These predictions are compared to the "label_verbose" column in the input CSV, which is a comma separated list of ground-truth annotations of each variable as adverse, non-adverse, notPresent (ex: HOUSING:notPresent, SOCIAL_SUPPORT:non-adverse, RELATIONSHIP:adverse, etc.). Run the evaluation code with the following command:

    cd performance_evaluation
    python evaluate_performance.py --predictions_path ../example_synthetic_data/example_data_labeled.csv --output_csv ../example_synthetic_data/example_data_evaluation_metrics.csv

See `python evaluate_performance.py -h` for additional evaluation options (ex: toggle task 2 evaluation, filter on specific notes, etc.)

## SDoH Prevalence Analysis

