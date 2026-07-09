from sklearn.metrics import classification_report, roc_auc_score, precision_recall_fscore_support, multilabel_confusion_matrix
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
import pandas as pd
import math
import numpy as np

# TODO: add more formal function documentation here
# Calculate confusion matrix to show where misclassifications occur
def multilabel_confusion_with_tp(y_true, y_pred, class_names):
    class_names.append("NA")
    n_classes = len(class_names)
    
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    
    for i in range(len(y_true)):
        true_labels = y_true[i]
        pred_labels = y_pred[i]

        # Drop new labels LLM made up
        for label in pred_labels:
            if label not in class_names:
                pred_labels.remove(label)

        # First remove cases where we correctly classified the note
        for label in true_labels:
            if label in pred_labels:
                idx = class_names.index(label)
                matrix[idx,idx] += 1
                true_labels.remove(label)
                pred_labels.remove(label)
        if len(true_labels) or len(pred_labels) > 0:
            
            # Case where we have extra labels that weren't in the original annotation
            if len(true_labels) == 0:
                for label in pred_labels:
                    idx = class_names.index(label)
                    matrix[n_classes-1, idx] += 1

            # Case where the prediction is missing labels that were in the original annotation
            if len(pred_labels) == 0:
                for label in true_labels:
                    idx = class_names.index(label)
                    matrix[idx, n_classes-1] += 1
            
            for label in true_labels:
                idx = class_names.index(label)
                for label2 in pred_labels:
                    idx2 = class_names.index(label2)
                    matrix[idx, idx2] += 1
    return pd.DataFrame(matrix, index=class_names, columns=class_names)

def aggregate_labels(labels):
    all_annotations = set()
    for label in labels:
        annotations = label.split(",")
        all_annotations.update(annotations)
    if len(all_annotations) > 1:
       all_annotations.discard("NO_SDOH")
    all_annotations.discard("")
    all_annotations = list(all_annotations)
    return ",".join(all_annotations)

def add_adverse_label(df):
    adverse_annotations = []
    for i in range(len(df)):
        curr_note_annotation = []
        full_annotation = df.iloc[i]["label_verbose"]
        variables = full_annotation.split(",")
        for variable in variables:
            var, val = variable.split(":")
            if val == "adverse":
                curr_note_annotation.append(var)
        if curr_note_annotation == []:
            adverse_annotations.append("NO_SDOH")
        else:
            adverse_annotations.append(",".join(curr_note_annotation))
    df['label_adverse'] = adverse_annotations

def label_post_processing(ground_truth, predictions, mimicIII = False):
    # Drop NAs in predictions
    predictions = ["" if pd.isna(x) else x for x in predictions]

    # split multiple labels into list of labels
    preds_cleaned = [[label.strip() for label in p.split(",")] for p in predictions]
    gt = [[label.strip() for label in g.split(",")] for g in ground_truth]

    if mimicIII:
        gt_cleaned = gt
        preds_cleaned = preds_cleaned
    else:
        # Remove NO_SDOH from both gt and preds since it is mutually exclusive with any other annotation
        gt_cleaned = [[lab for lab in labs if lab != "NO_SDOH"] for labs in gt]
        preds_cleaned = [[lab for lab in labs if lab != "NO_SDOH"] for labs in preds_cleaned]

    return gt_cleaned, preds_cleaned

def compute_eval_metrics(predictions, ground_truth, label_set, output_csv):
    # Sanity check: Length of predictions and ground_truth are identical after any post-processing
    print(f"Length of predictions and ground_truth are identical: {len(predictions) == len(ground_truth)}")
    
    # Transform for multi-label case
    mlb = MultiLabelBinarizer(classes = label_set)
    labels = mlb.fit_transform(ground_truth)
    preds = mlb.transform(predictions)
    print(f"Variables included for scoring: {list(mlb.classes_)}\n")
    #print(multilabel_confusion_with_tp(gt, preds_cleaned, list(mlb.classes_)))

    # Compute classification metrics
    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds)
    micro_f1  = precision_recall_fscore_support(labels, preds, average='micro')[2]
    weight_f1 = precision_recall_fscore_support(labels, preds, average='weighted')[2]
    macro_f1 = precision_recall_fscore_support(labels, preds, average='macro')[2]

    metrics_out = {'macro_f1':macro_f1, 'micro_f1': micro_f1, 'weighted_f1': weight_f1}
    for i, lab in enumerate(list(mlb.classes_)):
        metrics_out['precision_'+str(lab)] = prec[i]
        metrics_out['recall_'+str(lab)] = rec[i]
        metrics_out['f1_'+str(lab)] = f1[i]

    print(f"Macro F1 = {macro_f1}")
    print(f"Micro F1 = {micro_f1}")
    print(f"Weighted F1 = {weight_f1}")

    prec, rec, f1, _ = precision_recall_fscore_support(labels, preds, average = "micro")
    print(f"Precision = {prec}")
    print(f"Recall = {rec}")
    print(classification_report(labels, preds, target_names=list(mlb.classes_), zero_division = 0))

    dict_metrics = classification_report(labels, preds, target_names=list(mlb.classes_), zero_division = 0, output_dict = True)
    df = pd.DataFrame(dict_metrics).transpose()
    df = df.reset_index(names="variable")
    df.to_csv(output_csv, index = False)

def recover_annotation_task1_mimicIII(df):
    for variable in ["TRANSPORTATION", "EMPLOYMENT", "HOUSING", "PARENT", "SUPPORT", "RELATIONSHIP"]:
        df[variable] = df.filter(regex = f"^{variable}", axis = 1).sum(axis = 1)
    
    labels = []
    for i in range(len(df)):
        annotations = []
        for variable in ["TRANSPORTATION", "EMPLOYMENT", "HOUSING", "PARENT", "SUPPORT", "RELATIONSHIP"]:
            if df.iloc[i][variable] > 0.0:
                if variable == "SUPPORT":
                    annotations.append("SOCIAL_SUPPORT")
                elif variable == "PARENT":
                    annotations.append("PARENTAL")
                else:
                    annotations.append(variable)
        if annotations == []:
            labels.append("NO_SDOH")
        else:
            labels.append(",".join(annotations))
    df["label"] = labels

def recover_annotation_task2_mimicIII(df):
    adverse_attributes_geuvara = ['TRANSPORTATION_distance', 'TRANSPORTATION_resource',
        'TRANSPORTATION_other', 'HOUSING_poor', 'HOUSING_undomiciled','HOUSING_other',
        'RELATIONSHIP_divorced', 'RELATIONSHIP_widowed', 'RELATIONSHIP_single',
        'PARENT','EMPLOYMENT_underemployed','EMPLOYMENT_unemployed', 'EMPLOYMENT_disability', 'EMPLOYMENT_retired',
        'EMPLOYMENT_student','SUPPORT_minus']
    labels = []
    for i in range(len(df)):
        annotations = []
        for variable in adverse_attributes_geuvara:
            if df.iloc[i][variable] > 0.0:
                var_label = variable.split("_")[0]
                if var_label == "SUPPORT":
                    annotations.append("SOCIAL_SUPPORT")
                elif var_label == "PARENT":
                    annotations.append("PARENTAL")
                else:
                    annotations.append(var_label)
        if annotations == []:
            labels.append("NO_SDOH")
        else:
            labels.append(",".join(annotations))
    df["label_adverse"] = labels