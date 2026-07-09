import argparse
from evaluation_helpers import *

# Argument parsing for command line runs
parser = argparse.ArgumentParser(
                    prog='Annotation_eval',
                    description='Given a set of predictions and ground truth labels, evaluate model performance in SDoH extraction task')

parser.add_argument("--predictions_path", help = "Path with predicted annotations")
parser.add_argument("--task2", action = "store_true", help = "evaluate predictions for adverse vs. non-adverse/notPresent for all SDoH variables. Otherwise, evaluate presence/absense of each SDoH (Task 1).")
parser.add_argument("--filter_notes", help = "Provide a file that contains Note_IDs to filter input csv on. Will calculate evaluation metrics on full input csv and filtered subset.")
parser.add_argument("--output_csv", help = "Where to store the per-variable performance classification report as pandas csv")
args = parser.parse_args()
print(f"Predicted annotations: {args.predictions_path}")

# Read in ground truth labels & predicted labels
input = pd.read_csv(args.predictions_path)
# TODO: make more general based on ground truth labels
labels = ["EDUCATION", "EMPLOYMENT", "HOUSING", "PARENTAL", "RELATIONSHIP", "SOCIAL_SUPPORT", "TRANSPORTATION"]
mimicIII = False
reference_column = "label"

# MIMIC-III did not include Education, so we need to drop it from the list of classes
# They also include NO_SDOH as a label in performance evaluation so we will include it here
# Also need to transform base labels to a label column usable in our evaluation schema
if "mimicIII" in args.predictions_path:
    labels = ["EMPLOYMENT", "HOUSING", "PARENTAL", "RELATIONSHIP", "SOCIAL_SUPPORT", "TRANSPORTATION", "NO_SDOH"]
    if args.task2:
        recover_annotation_task2_mimicIII(input)
        mimicIII = True
        reference_column = "label_adverse"

    else:
        recover_annotation_task1_mimicIII(input)
        mimicIII = True

else:
    if args.task2:
        add_adverse_label(input)
        reference_column = "label_adverse"
        # remove education since there are no adverse mentions in the Emory dataset (undefined how to eval)
        labels = ["EMPLOYMENT", "HOUSING", "RELATIONSHIP", "SOCIAL_SUPPORT", "TRANSPORTATION", "PARENTAL"]

        # If doing triple-annotated subset, also need to remove Parental, since there are no positive examples
        if args.filter_notes:
            labels = ["EMPLOYMENT", "HOUSING", "RELATIONSHIP", "SOCIAL_SUPPORT", "TRANSPORTATION"]

# Label post-processing: if predictions were done line-by-line, aggregate to form a note-level prediction for scoring
if "Line" in input.columns:
    condensed_df = (
        input.groupby(["Patient_ID", "Note_ID"])["Prediction"]
        .apply(aggregate_labels)
        .reset_index())
    predictions = condensed_df["Prediction"].to_list()
    condensed_labels = input.groupby(["Patient_ID", "Note_ID"])[reference_column].apply(lambda x: list(set(x))[0]).reset_index()
    ground_truth = condensed_labels[reference_column].to_list()
    
    # Sanity check: order of Note IDs in predictions vs ground truth are identical 
    check = np.all(condensed_df.Note_ID == condensed_labels.Note_ID)
    print(f"Note order identical between predictions and ground truth reference: {check}")

    # pull note ids corresponding to triple-annotated subset & filter predictions & ground truth for those notes (will calculate metrics on this subset independently)
    if args.filter_notes:
        subset_note_ids = pd.read_csv(args.filter_notes)["Note_ID"]
        predictions_subset = condensed_df[condensed_df.Note_ID.isin(list(subset_note_ids))]
        ground_truth_subset = condensed_labels[condensed_labels.Note_ID.isin(list(subset_note_ids))]
        predictions_subset = predictions_subset["Prediction"].to_list()
        ground_truth_subset = ground_truth_subset[reference_column].to_list()
else:
    predictions = input["Prediction"].to_list()
    ground_truth = input[reference_column].to_list()

if args.filter_notes:
    #Calculate metrics on designated subset
    print(f"***** Evaluation Results on Subset (n = {len(predictions_subset)}) *****\n")
    gt_cleaned, preds_cleaned = label_post_processing(ground_truth_subset, predictions_subset, mimicIII)
    compute_eval_metrics(preds_cleaned, gt_cleaned, labels, args.output_csv)

else:
    # Calculate metrics on full set
    print("***** Evaluation Results on Full Dataset *****\n")
    gt_cleaned, preds_cleaned = label_post_processing(ground_truth, predictions, mimicIII)
    compute_eval_metrics(preds_cleaned, gt_cleaned, labels, args.output_csv)