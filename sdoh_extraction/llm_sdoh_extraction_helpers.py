def generate_prompt_zero_shot_binary(note, label, include_variable_explanation = False, verbose_labels = False, mimic_var_defs = False):
    """Generates a prompt to conduct zero_binary SDOH annotation.

    Args:
        note (string): input clinical note text.
        label (string): SDoH variable that LLM will aim to identify.
        include_variable_explanation (bool): whether to include variable explanations in prompt header.
        verbose_labels (bool): whether LLM will identify specifically adverse mentions of target SDoH.
        mimic_var_defs (bool): toggles SDoH variable definitions to reflect annotation schema of Guevara et al.

    Returns:
        string: formatted zero_binary prompt for input to LLM.
    """

    if verbose_labels:
        messages = f"""
        ### Instruction:
        You are a clinical annotator trying to identify if an adverse mention of the social determinant of health {label} is present in the input clinical note.
        Be sure to label based on note text, not section headers within the note.
        Is an adverse mention of the social determinant of health {label} present in this note? Please provide only a 1 if an averse mention is present or a 0 otherwise.
    
        ### Input:
        {note}
    
        ### Response:
        """
    
        if include_variable_explanation:
            explanations = {"RELATIONSHIP": "the patient has a relationship with a romantic partner. Adverse mentions of this variable include domestic violence, widowed patients, etc.",
                            "EMPLOYMENT": "the patient's employment status. Adverse mentions of this variable include unemployment, enrollment in disability benefits, etc.",
                            "HOUSING": "the patient's living situation. Adverse mentions of this variable include housing instability, an unsafe home environment, etc.",
                            "TRANSPORTATION": "the patient's access to modes of transport for medical appointments, including personal vehicles and public transit. Adverse mentions of this variable include lack of transport, distant travel, etc.",
                            "PARENTAL": "whether the patient is a parent. Adverse mentions of this variable include having minor children, single parenting, etc.",
                            "SOCIAL_SUPPORT": "whether the patient has a support network, including support from social workers, family, friends, or romantic partners. Adverse mentions of this variable include isolation, loneliness, etc.",
                            "EDUCATION": "the patient's educational level, such as high school, college, etc. Adverse mentions of this variable include a lack of formal education."}
        # Adjust according to Guevara et al. annotation guideline
        if mimic_var_defs:
            explanations["HOUSING"] = "a challenge relating to the place of residence of the patient. Adverse mentions of this variable include struggling to afford housing, homelessness, etc"
            explanations["TRANSPORTATION"] = "a patient's inability to get to/from their healthcare visits. Adverse mentions of this variable include traveline long distances, lack of resources, etc"
            explanations["RELATIONSHIP"] = "evidence that a patient is married, in a partnership, divorced/separated, single, or widowed. Adverse mentions of this variable include widowed, divorced, and single patients"
            explanations["PARENTAL"] = "a patient being a parent to at least one child who is a minor (under 18 years old). Teenage children are considered minors. Adverse mentions include being a parent to a minor child"
            explanations["EMPLOYMENT"] = "the patient is employed (a paid job), unemployed, retired, or a current student. Adverse mentions of this variable include unemployed, underemployed, and disability"
            explanations["SOCIAL_SUPPORT"] = "a patient is actively receiving care support (emotional, health, financial, etc.) from people that are not a part of the patient's healthcare team (doctor, nurse, therapist, social worker, case worker, etc.). Do not annotate if the note simply mentions a person accompanying the patient unless there is an explicit act of care. Adverse mentions of this variable is description of a lack of social support"
        
        explanation_string = f"The variable {label} is defined as \"{explanations[label]}\".\n"
        insert_idx = messages.index(f"Is an adverse mention of the social determinant of health {label} present in this note? Please provide only a 1 if an averse mention is present or a 0 otherwise.")
        messages = messages[:insert_idx] + explanation_string + messages[insert_idx:]
    else:
        messages = f"""
        ### Instruction:
        You are a clinical annotator trying to identify if the social determinant of health {label} is present in the input clinical note.
        Be sure to label based on note text, not section headers within the note.
        Is the social determinant of health {label} present in this note? Please provide only a 1 if it is present or a 0 if it is not present.
    
        ### Input:
        {note}
    
        ### Response:
        """
    
        if include_variable_explanation:
            explanations = {"RELATIONSHIP": "the patient has a relationship with a romantic partner",
                            "EMPLOYMENT": "the patient's employment status",
                            "HOUSING": "the patient's living situation",
                            "TRANSPORTATION": "the patient's access to modes of transport for medical appointments, including personal vehicles and public transit",
                            "PARENTAL": "whether the patient is a parent",
                            "SOCIAL_SUPPORT": "whether the patient has a support network, including support from social workers, family, friends, or romantic partners",
                            "EDUCATION": "the patient's educational level, such as high school, college, etc."}
            
        # Adjust according to Guevara et al. annotation guideline
        if mimic_var_defs:
            explanations["HOUSING"] = "a challenge relating to the place of residence of the patient"
            explanations["TRANSPORTATION"] = "a patient's inability to get to/from their healthcare visits"
            explanations["RELATIONSHIP"] = "evidence that a patient is married, in a partnership, divorced/separated, single, or widowed"
            explanations["PARENTAL"] = "a patient being a parent to at least one child who is a minor (under 18 years old). Teenage children are considered minors"
            explanations["EMPLOYMENT"] = "the patient is employed (a paid job), unemployed, retired, or a current student"
            explanations["SOCIAL_SUPPORT"] = "a patient is actively receiving care support (emotional, health, financial, etc.) from people that are not a part of the patient's healthcare team (doctor, nurse, therapist, social worker, case worker, etc.). Do not annotate if the note simply mentions a person accompanying the patient unless there is an explicit act of care"
        explanation_string = f"The variable {label} is defined as \"{explanations[label]}\".\n"
        insert_idx = messages.index(f"Is the social determinant of health {label} present in this note? Please provide only a 1 if it is present or a 0 if it is not present.")
        messages = messages[:insert_idx] + explanation_string + messages[insert_idx:]

    return messages

def postprocess_generative(response):
    """Given raw LLM output, extracts relevant SDoH label and discards any additional model explanation.

    Args:
        response (string): raw, decoded output from LLM.

    Returns:
        string: post-processed SDoH label.
    """
    decoded = response.split("\n")[0]
    decoded = decoded.strip('\"[]- ')
            
    # Now get all labels if multiple provided
    decoded = decoded.split(",")
    decoded = [item.strip().strip("'],[").strip('"') for item in decoded]
    return ",".join(decoded)

def generate_prompt_zero_shot(note, labels, include_variable_explanation = False):
    """Generates a prompt to conduct zero shot SDOH annotation.

    Args:
        note (string): input clinical note text.
        labels (string): SDoH variable that LLM will aim to identify.
        include_variable_explanation (bool): whether to include variable explanations in prompt header.

    Returns:
        string: formatted zero shot prompt for input to LLM.
    """

    messages = f"""
    ### Instruction:
    You are a clinical annotator trying to identify if a social determinant of health is present in a given clinical note.
    Social determinants of health should be selected from this list: {labels}
    Be sure to label based on note text, not section headers within the note.
    Please only provide the social determinants of health labels and nothing else in your response.

    ### Input:
    {note}

    ### Response:
    """

    if include_variable_explanation:
        explanation = """Each variable of interest is defined as follows:
        1. RELATIONSHIP - the patient has a relationship with a romantic partner
        2. EMPLOYMENT - the patient's employment status
        3. HOUSING - the patient's living situation
        4. TRANSPORTATION - the patient's access to modes of transport for medical appointments, including personal vehicles and public transit
        5. PARENTAL - whether the patient is a parent 
        6. SOCIAL_SUPPORT - whether the patient has a support network, including support from social workers, family, friends, or romantic partners.
        7. EDUCATION - the patient's educational level, such as high school, college, etc.
        8. NO_SDOH - no social determinant of health is mentioned in the input note
        """

        insert_idx = messages.index("Social determinants of health should be selected from this list:")
        messages = messages[:insert_idx] + explanation + messages[insert_idx:]

    return messages