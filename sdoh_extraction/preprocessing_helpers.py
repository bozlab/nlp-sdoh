import medspacy
import pandas as pd
import numpy as np
import medspacy
from medspacy.section_detection import Sectionizer, SectionRule
import re

def break_note_sentence_wise_spacy(note_text, model):
    """Splits an input note text into sentences using medspacey.

    Args:
        note_text (string): input clinical note text that contains one or more sentences.
        model (medspacy model object): pre-loaded medspacy model.

    Returns:
        array: list of output sentences.
    """
    doc = model(note_text)
    return [sent for _,sent in enumerate(doc.sents)]

def generate_sentence_wise_df(input_df):
    """Given a DataFrame of clinical notes (rows), splits each raw note into sentences. The output CSV contains a row per clinical note sentence identified with the original Note_ID and Line number.

    Args:
        input_df (DataFrame): input clinical notes. DataFrame should have one row per clinical note, with a Note_ID column uniquely identifying each note

    Returns:
        DataFrame: Output DataFrame contains one row per note sentence. Each unique sentence is identifiable with the original Note_ID and Line number.
    """
    rows = []
    nlp = medspacy.load()
    for i in range(len(input_df)):
        base_cols = ["Patient_ID", "Note_ID", "Note_Type"]
        if "label" in input_df.columns:
            base_cols.append("label")
        if "label_verbose" in input_df.columns:
            base_cols.append("label_verbose")
        base_information = input_df.iloc[i][base_cols].to_dict()
        note_sentences = break_note_sentence_wise_spacy(input_df.iloc[i]["text"], nlp)
        for j in range(len(note_sentences)):
            row = base_information.copy()
            row["Line"] = j
            row["text"] = note_sentences[j]
            rows.append(row)
    return pd.DataFrame(rows)

def preprocess_note(text):
    """Filters sections within note and, for lengthy Impression/Plan sections, searches for SDoH-associated keywords.

    Args:
        text (string): input clinical note text.

    Returns:
        string: condensed note text.
    """

    # Prepare medSpacy model according to config/custom_sections.json
    nlp = medspacy.load(medspacy_enable='default')
    sectionizer = Sectionizer(nlp, rules="config/custom_sections.json", name="custom_sectionizer")
    doc = nlp(text)
    sectionizer(doc)

    n_sections = len(doc._.section_titles)
    revised_note = ""

    for i in range(n_sections):
        if doc._.section_categories[i]:
            if "retain" in doc._.section_categories[i]:
                if "impression_plan" in doc._.section_categories[i]:
                    desired_lines = ["Impression", "impression", "code", "Code", "DNR", "Palliative", "palliative", "dispo", "discharge", "Dispo", "home", "advanced care", 
                                     "advanced directive", "family", "husband", "wife", " son ","daughter", "sister", "brother", "sibling", "friends", "POA", "goal of care", "goals of care"]
                    lines = [x for x in str(doc._.section_bodies[i]).split('\n') if x != ""]
                    keep = False
                    section_snippet = ""
                    for line in lines:
                        retain = False
                        for flag_word in desired_lines:
                            if flag_word in line:
                                retain = True
                                keep = True
                        if retain:
                            section_snippet = section_snippet + f"\n\t{line}"
                    if keep:
                        revised_note = revised_note + f"{doc._.section_titles[i]}{section_snippet}\n"
                else:
                    revised_note = revised_note + f"{doc._.section_titles[i]}\n\t{str(doc._.section_bodies[i]).strip()}\n"
    
    # need to handle case where no sections match (a few notes have no section titles)
    if n_sections == 1:
        revised_note = text

    # Now remove unnecessary line breaks & provider signatures
    # pattern looks for [last], [first] [MI.] - [mm]/[dd]/[yyyy] [tt]:[ss]
    pattern1 = r"^[A-Za-z'\-]+,\s+[A-Za-z'\-]+(?:\s+[A-Z]\.?)?\s+-\s+\d{1,2}/\d{1,2}/\d{4}\s+\d{1,2}:\d{2}$"
    # Often found in the social work notes, looks like MM/DD/YYYY HH:SS (ET) [Provider name]:
    pattern2 = r"\d{1,2}/\d{1,2}/\d{4} \d{1,2}:\d{2} \(ET\)\s+[^:]+:$"
    exclude = ["", ".","Yes", "Yes ", "..", "Note :", "Note:", "Nursing Progress Note", "Winship Cancer Institute.", "Nursing Progress Note ", "Recommendation/", "Nursing Outcome Note"]
    non_empty = []
    lines = revised_note.splitlines()
    for line in lines:
        if line.strip() not in exclude:
            if not re.match(pattern1, line.strip()) and not re.match(pattern2, line.strip()):
                non_empty.append(line)
    return "\n".join(non_empty)