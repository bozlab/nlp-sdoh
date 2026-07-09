import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from transformers.utils import logging
import torch
import argparse
import sys
import os
import json
import time
from llm_sdoh_extraction_helpers import *

# Argument parsing for command line runs
parser = argparse.ArgumentParser(
                    prog='LLM_annotations',
                    description='Annotate provided data using a zero-shot LLM. Input dataset should be formatted as a csv with a "text" column containing clinical notes to annotate.')

parser.add_argument("--approach", help = "whether to perform (a) zero (b) zero_binary approach")
parser.add_argument("--model", help = "whether to use (a) llama3.1-8B (b) llama3.1-70B (c) medgemma-27B (d) gemma3-27B")
parser.add_argument("--input_path", help = "Path to notes to annotate")
parser.add_argument("--output_path", help = "Path to write resulting annotations")
parser.add_argument("--include_var_explanations", action = 'store_true', help = "(optional) include variable explanations as part of prompt header")
parser.add_argument("--start_ind", help = "(optional) starting row index of input dataframe to annotate (ex: for conducting parallel batches of annotations)")
parser.add_argument("--end_ind", help = " (optinal) ending row index of input dataframe to annotate (ex: for conducting parallel batches of annotations)")
parser.add_argument("--subset_verbose_annotations", "-v", help = "(optional) request LLM annotate for adverse mention of SDoH. User can input path to results from the present/notPresent task and LLM annotates only notes for which it already identified a presence of SDoH.")
args = parser.parse_args()

# Security features to make sure only local models are used & no prompts are communicated externally
logging.set_verbosity_error()
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

# Setting seeds to try to get deterministic LLM responses
# This transformers wrapper should set the numpy, random, and torch seeds
set_seed(42)

# Load model
print("Loading model....")
model_load_start = time.time()
with open("config/model_path_config.json", "r") as file:
    model_paths = json.load(file)
model_path = model_paths[args.model]
print(f"Model path = {model_path}")

if args.model == "llama3.1-8B":
    model = AutoModelForCausalLM.from_pretrained(model_path, 
                                            torch_dtype=torch.float16, 
                                            device_map="auto", 
                                            local_files_only=True,
                                            do_sample = False,
                                            temperature = 0)
elif args.model == "llama3.1-70B":
    quantization_config = BitsAndBytesConfig(load_in_4bit=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, 
                                            torch_dtype=torch.float16, 
                                            device_map="auto", 
                                            quantization_config=quantization_config,
                                            local_files_only=True,
                                            do_sample = False,
                                            temperature = 0)
elif args.model == "medgemma-27B":
    quantization_config = BitsAndBytesConfig(load_in_4bit=True)
    model = AutoModelForCausalLM.from_pretrained(model_path,
        device_map="auto",                     
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16,
        temperature = 0,
        do_sample = False,
        local_files_only=True)

elif args.model == "gemma3-27B":
    quantization_config = BitsAndBytesConfig(load_in_4bit=True)
    model = AutoModelForCausalLM.from_pretrained(model_path,
        device_map="auto",                     
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16,
        temperature = 0,
        do_sample = False,
        local_files_only=True)

else:
    model_path = ""

tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model_load_end = time.time()
print(f"Time to load model & tokenizer = {model_load_end - model_load_start:.4f} seconds")

# Load input dataset
print(f"Input file = {args.input_path}")

if ".xlsx" in args.input_path:
    test_data = pd.read_excel(args.input_path)
    test_data["text"] = test_data["Condensed_Note_Text"]
else:
    test_data = pd.read_csv(args.input_path)

if args.start_ind and args.end_ind:
    print(f"Annotating rows {args.start_ind} - {args.end_ind}")
    test_data = test_data.iloc[int(args.start_ind):int(args.end_ind)].reset_index()

prompt_generation_start = time.time()
labels = ['RELATIONSHIP', 'EMPLOYMENT', 'HOUSING', 'TRANSPORTATION', 'PARENTAL', 'SOCIAL_SUPPORT', "EDUCATION", "NO_SDOH"]
test_data['Prediction'] = ""

# Flag to toggle variable explanations based on dataset used
mimic_flag = False
if "MIMICIII" in args.input_path:
    mimic_flag = True

# User specifies that the LLM should annotate for adverse/non-adverse mention of a given SDoH. The user supplies annotations from a previous run & LLM will only annotate notes previously annotated as having mention of an SDoH
verbose_annotations_flag = False
if args.subset_verbose_annotations:
    verbose_annotations_flag = True
    task1_annotations = pd.read_csv(args.subset_verbose_annotations)

    # If doing a batch of notes, should subset the task 1 annotations as well
    if args.start_ind and args.end_ind:
        task1_annotations = task1_annotations.iloc[int(args.start_ind):int(args.end_ind)].reset_index()

    # Quick checks to ensure the reference, task1 annotations match the input dataframe
    if not len(task1_annotations) == len(test_data) or not np.all(task1_annotations.Note_ID == test_data.Note_ID):
        print("Error! The input task1 annotation dataframe does not align to the input dataframe for task2!")

# Generate prompts according to learning strategy (zero or zero_binary)
if args.approach == "zero":
    print("Zero shot annotation...")
    print(f"\t SDoH Variable Explanations included = {args.include_var_explanations}")
    test_data["prompt"] = test_data["text"].apply(lambda x: generate_prompt_zero_shot(x, labels, args.include_var_explanations))

if args.approach == "zero_binary":
    print("Zero shot annotation with binary prompts...")
    print(f"\t SDoH Variable Explanations included = {args.include_var_explanations}")
    # Note: for task 2, it's just easier to generate all prompts and down the line only run inference on a subset of variables
    for sdoh_label in labels[:-1]:
        test_data[f"{sdoh_label}_prompt"] = test_data["text"].apply(lambda x: generate_prompt_zero_shot_binary(x, sdoh_label, args.include_var_explanations, verbose_labels = verbose_annotations_flag, mimic_var_defs = mimic_flag))
prompt_generation_end = time.time()
print(f"Time to generate prompts for each note = {prompt_generation_end - prompt_generation_start:.4f} seconds")


inference_start = time.time()
# Call model on prompts, differs between binary and single prompt approaches
if "binary" in args.approach:
    for i in range(len(test_data)):
        predictions = []
        label_list = labels
        
        # For Task 2, only annotate on variables identified in Task 1 (Prediction column from args.subset_verbose_annotations file)
        if verbose_annotations_flag:
            # label_list should only contain SDoH identified in previous round
            annotations = task1_annotations.iloc[i].Prediction.split(",")
            label_list = [elem.strip() for elem in annotations if elem.strip() != "NO_SDOH"]
        
        # Otherwise, use all SDoH labels for prompting
        else:
            label_list = labels[:-1]

        for variable in label_list:
            inputs = tokenizer(test_data.iloc[i][f"{variable}_prompt"], return_tensors="pt").to(model.device)
            outputs = model.generate(**inputs, max_new_tokens=20, temperature=0.0, do_sample=False, eos_token_id=tokenizer.eos_token_id)
            generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
            decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
            if postprocess_generative(decoded) == "1":
                predictions.append(variable)
        
        if predictions == []:
            predictions = ["NO_SDOH"]
        test_data.loc[i,"Prediction"] = ",".join(predictions)

else:
    for i in range(len(test_data)):
        if (i + 1) % 500 == 0:
                print(f"Processed {i + 1} notes...")
        inputs = tokenizer(test_data.iloc[i]["prompt"], return_tensors="pt").to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=20, temperature=0.0, do_sample=False, eos_token_id=tokenizer.eos_token_id)
        generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
        test_data.loc[i,"Prediction"] = postprocess_generative(decoded)
inference_end = time.time()
print(f"Time to generate SDoH labels = {inference_end - inference_start:.4f} seconds")


# File gets too large if the prompt + note text is in the results csv, so let's drop & record the prompt in the log file
for col_name in test_data.columns:
    if "prompt" in col_name:
        example = test_data.iloc[0][col_name]
        template = example[:example.index("### Input:")]
        print(f"{col_name} template: \n{template}\n")
        test_data.drop(columns = [col_name], inplace = True)

# let's also drop the real notes' note text since it gets long
if "Condensed_Note_Text" in test_data.columns:
    test_data.drop(columns = ["Condensed_Note_Text", "text"], inplace = True)
print(f"Annotations complete, writing to results file: {args.output_path}")
test_data.to_csv(args.output_path, index = False)