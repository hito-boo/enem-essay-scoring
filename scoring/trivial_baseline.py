import ast
from collections import Counter
import numpy as np
import pandas as pd
from datasets import load_dataset
from metrics import calculate_enem_metrics

def extract_competency_classes(split_dataset, comp_idx, step=40):
    raw_grades = []
    for g in split_dataset["grades"]:
        if isinstance(g, str):
            g = ast.literal_eval(g)
        raw_grades.append(g[comp_idx])

    arr = np.array(raw_grades, dtype=float)
    if arr.max() > 5:
        arr = np.round(arr / step)
    return arr.astype(int)

def format(value, decimals):
    return f"{value:.{decimals}f}".replace(".", ",")

def main():
    dataset = load_dataset("kamel-usp/aes_enem_dataset", "JBCS2025")

    train_split = dataset["train"]
    test_split = dataset["test"]

    results = []
    majority_info = []

    for i in range(5):
        comp_name = f"C{i + 1}"

        y_train = extract_competency_classes(train_split, i)
        y_test = extract_competency_classes(test_split, i)

        majority_class, count = Counter(y_train).most_common(1)[0]
        majority_info.append(
            f"{comp_name}: class {majority_class} (grade {majority_class * 40}) "
            f"- {count}/{len(y_train)} ({count / len(y_train):.1%}) in train"
        )

        y_pred = np.full_like(y_test, fill_value=majority_class)

        metrics = calculate_enem_metrics(y_test, y_pred, step=40)

        results.append({
            "Comp.": comp_name,
            "QWK": metrics["QWK"],
            "RMSE": metrics["RMSE"],
            "F1-Macro": metrics["F1_Macro"],
            "F1-Pond.": metrics["F1_Weighted"],
            "Acc": metrics["Acc"],
            "AccR": metrics["Acc_Relaxed"],
            "AccE": metrics["Acc_Enem"],
        })

    df_num = pd.DataFrame(results)

    mean_row = {"Comp.": "Mean"}
    for col in ["QWK", "RMSE", "F1-Macro", "F1-Pond.", "Acc", "AccR", "AccE"]:
        mean_row[col] = df_num[col].mean()

    df_num = pd.concat([df_num, pd.DataFrame([mean_row])], ignore_index=True)

    df_formatted = pd.DataFrame()
    df_formatted["Comp."] = df_num["Comp."]
    for col in ["QWK", "RMSE", "F1-Macro", "F1-Pond.", "Acc", "AccR", "AccE"]:
        decimals = 2 if col == "RMSE" else 3
        df_formatted[col] = df_num[col].apply(lambda x: format(x, decimals))

    print("\nPredominant classes identified in the training set:")
    for info in majority_info:
        print(f"  - {info}")

    print("\nTable - Predictive performance of the trivial baseline (majority class) on the test set:\n")
    print(df_formatted.to_string(index=False))

    csv_ptbr_path = "baseline_trivial_jbcs2025_ptbr.csv"
    df_formatted.to_csv(csv_ptbr_path, index=False, sep=";", encoding="utf-8-sig")

if __name__ == "__main__":
    main()