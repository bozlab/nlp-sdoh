import pandas as pd
import numpy as np
import argparse
import re
from preprocessing_helpers import *

# Argument parsing for command line runs
parser = argparse.ArgumentParser(
                    prog='Note_preprocessing',
                    description='Given a CSV of clinical notes, conducts the following preprocessing pipeline: 1) Filter by note type 2) Filter by note sections 3) Filter content within sections 4) split notes by sentence (optional)')

parser.add_argument("--input_path", help = "Path to input notes (before preprocessing)")
parser.add_argument("--split_note_sentence_wise", action = "store_true", help = "Split all notes in df sentence-wise")
parser.add_argument("--output_path", help = "Path to write resulting preprocessed notes")
args = parser.parse_args()

# Read in input notes according to file format
print(f"Reading input data from {args.input_path}")
if args.input_path[-3:] == "csv":
    input_df = pd.read_csv(args.input_path)
else:
    input_df = pd.read_excel(args.input_path)

# Step 1: Select notes designated in config/note_types.xlsx
select_note_types = pd.read_excel("config/note_types.xlsx")
select_note_types = select_note_types[select_note_types.include == 1]
accepted_notes = select_note_types['note_type'].to_list()
pattern = '|'.join(re.escape(s) for s in accepted_notes)
filtered_set = input_df[input_df["Note_Type"].str.contains(pattern, case=False, na=False)]

print("***** Step 1: Filter based on note type *****")
print(f"Total notes before note type filtering = {len(input_df)}")
print(f"Total notes after note type filtering = {len(filtered_set)}\n")

# Step 2 & 3: Select sections within notes according to config/custom_sections.json & filter lines within lengthy sections
print("***** Steps 2 & 3: Filter based on note sections and filter content within lengthy sections *****")
filtered_set["text"] = filtered_set["raw_text"].apply(preprocess_note)
print(f"Total notes after section filtering = {len(filtered_set)}\n")

# Step 4 (optional): Split into distinct sentences
if args.split_note_sentence_wise:
    print("\n***** Steps 4: Split each note into distinct sentences *****")
    resulting_df = generate_sentence_wise_df(filtered_set)
    print(f"Number of notes = {len(resulting_df.Note_ID.unique())}")
    print(f"Number of sentences = {len(resulting_df)}")
    print(f"Writing resulting dataframe to {args.output_path}")
    resulting_df.to_csv(args.output_path, index = False)
else:
    filtered_set.to_csv(args.output_path, index = False)