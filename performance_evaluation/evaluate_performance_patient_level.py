import argparse
from evaluation_helpers import *

# Argument parsing for command line runs
parser = argparse.ArgumentParser(
                    prog='Annotation_eval',
                    description='Given a set of predictions and ground truth labels, evaluate model performance in SDoH extraction task')

parser.add_argument("--predictions_path", help = "Path with predicted annotations")
parser.add_argument("--task2", action = "store_true", help = "evaluate predictions for adverse vs. non-adverse/notPresent for all SDoH variables. Otherwise, evaluate presence/absense of each SDoH (Task 1).")
parser.add_argument("--filter_notes", help = "Provide a file that contains Patient_IDs to filter input csv on. Will calculate evaluation metrics on full input csv and filtered subset.")
parser.add_argument("--output_csv", help = "Where to store the per-variable performance classification report as pandas csv")
args = parser.parse_args()
print(f"Predicted annotations: {args.predictions_path}")

# Read in ground truth labels & predicted labels
input = pd.read_csv(args.predictions_path)
mimicIII = False
# TODO: make more general based on ground truth labels
labels = ["EDUCATION", "EMPLOYMENT", "HOUSING", "PARENTAL", "RELATIONSHIP", "SOCIAL_SUPPORT", "TRANSPORTATION"]
reference_column = "label"

# From the note-level predictions, we'll aggregate to patient level
condensed_df = (
    input.groupby(["Patient_ID"])["Prediction"]
    .apply(aggregate_labels)
    .reset_index())
predictions = condensed_df["Prediction"].to_list()

# also need to aggregate ground truth labels to patient level
# For task 1, this is just the label column
# For task 2, we need to extract adverse mentions from the label_verbose column
if args.task2:
    add_adverse_label(input)
    reference_column = "label_adverse"
    # remove education since there are no adverse mentions in the Emory dataset (undefined how to eval)
    labels = ["EMPLOYMENT", "HOUSING", "RELATIONSHIP", "SOCIAL_SUPPORT", "TRANSPORTATION", "PARENTAL"]

    # If doing triple-annotated subset, also need to remove Parental, since there are no positive examples
    if args.filter_notes:
        labels = ["EMPLOYMENT", "HOUSING", "RELATIONSHIP", "SOCIAL_SUPPORT", "TRANSPORTATION"]
else:
    reference_column = "label"
    

condensed_labels = (
    input.groupby(["Patient_ID"])[reference_column]
    .apply(aggregate_labels)
    .reset_index())
ground_truth = condensed_labels[reference_column].to_list()
    
 # Sanity check: order of Note IDs in predictions vs ground truth are identical 
check = np.all(condensed_df.Patient_ID == condensed_labels.Patient_ID)
print(f"Patient order identical between predictions and ground truth reference: {check}")

# pull patient ids corresponding to triple-annotated subset & filter predictions & ground truth for those notes (will calculate metrics on this subset independently)
if args.filter_notes:
    subset_pt_ids = pd.read_csv(args.filter_notes)["Patient_ID"].unique()
    predictions_subset = condensed_df[condensed_df.Patient_ID.isin(list(subset_pt_ids))]
    ground_truth_subset = condensed_labels[condensed_labels.Patient_ID.isin(list(subset_pt_ids))]
    predictions_subset = predictions_subset["Prediction"].to_list()
    ground_truth_subset = ground_truth_subset[reference_column].to_list()
    print(f"***** Evaluation Results on Subset (n = {len(predictions_subset)}) *****\n")
    gt_cleaned, preds_cleaned = label_post_processing(ground_truth_subset, predictions_subset, mimicIII)
    compute_eval_metrics(preds_cleaned, gt_cleaned, labels, args.output_csv)

else:
    # Calculate metrics on full set
    print(f"***** Evaluation Results on Full Dataset (n = {len(predictions)}) *****\n")
    gt_cleaned, preds_cleaned = label_post_processing(ground_truth, predictions, mimicIII)
    compute_eval_metrics(preds_cleaned, gt_cleaned, labels, args.output_csv)

    