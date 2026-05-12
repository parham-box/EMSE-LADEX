import os
import csv
import statistics
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import os
import numpy as np
import pandas as pd

#load all data
APPROACHES = [
    "Industry-Baseline",
    "Industry-LADEX-ALG-LLM",
    "Industry-LADEX-ALG-NA",
    "Industry-LADEX-LLM-LLM",
    "Industry-LADEX-LLM-NA",
    "Public-Baseline",
    "Public-LADEX-ALG-LLM",
    "Public-LADEX-ALG-NA",
    "Public-LADEX-LLM-LLM",
    "Public-LADEX-LLM-NA"
    ]
industry_models = ["O4Mini", "gpt41mini"]
paged_models = ["O4Mini", "gpt41mini", "local"]
MODELS = list(sorted(set(industry_models + paged_models)))
RUNS = range(1, 6)
METRIC_TYPES = ["Completeness", "Correctness"]
#chose what two variants you want to compare
RQ = "RQ5"
m1 = "Public-LADEX-LLM-NA"
m2 = "Public-LADEX-LLM-LLM"
FILE_METHOD_MAP = {
    "llm_judge_results_gt_to_gen.csv": {
        "metric": "Completeness",
        "method": "LLM_Matcher"
    },
    "llm_judge_results_gen_to_gt.csv": {
        "metric": "Correctness",
        "method": "LLM_Matcher"
    }
}

# --- Data Storage ---
def nested_dict():
    return defaultdict(nested_dict)


# Store per-file values for stat test
all_data = {"Completeness": nested_dict(), "Correctness": nested_dict()}
all_data_per_file = {"Completeness": nested_dict(), "Correctness": nested_dict()}
methods_union = set()

# --- 1. Data Extraction ---
print("Starting data extraction...")
for approach in APPROACHES:
    print(f"  Processing Approach: {approach}")
    for model_base in MODELS:
        for run in RUNS:
            model_run_prefix = f"{model_base}-{run}"
            results_dir = f"./Results/{approach}/{model_run_prefix}/llm-as-judge-results"

            if not os.path.isdir(results_dir):
                print(f"    Skipping (not found): {results_dir}")
                continue

            # Loop through the specific files we care about
            for fname, info in FILE_METHOD_MAP.items():
                file_path = os.path.join(results_dir, fname)
                if not os.path.isfile(file_path):
                    print(f"      File not found: {file_path}")
                    continue

                metric_type = info["metric"]
                method = info["method"]
                methods_union.add(method)


                found_coverage = False
                print(f"      Reading file: {file_path}")
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        reader = csv.DictReader(f)
                        for row in reader:
                            if not row:
                                continue
                            # Skip summary/average lines
                            if row.get('file', '').strip().upper() == 'AVERAGE':
                                continue
                            # Read per-file coverage_1_to_2 values
                            file_id = row.get('file', None)
                            coverage_val = row.get('coverage_1_to_2', None)
                            # Only parse if file_id and coverage_val are not None and not empty
                            if file_id is not None and file_id.strip() != '' and coverage_val is not None and str(coverage_val).strip() != '':
                                try:
                                    coverage_val = float(coverage_val)
                                    all_data_per_file[metric_type][method][model_base][approach][run][file_id] = coverage_val
                                    found_coverage = True
                                except (ValueError, TypeError):
                                    print(f"      Error parsing coverage_1_to_2 value in: {file_path}, file: {file_id}")
                        # For backward compatibility, keep the average for summary report
                        # (use the old logic if needed)
                        f.seek(0)
                        reader = csv.reader(f)
                        for row in reader:
                            if not row:
                                continue
                            if row[0] == "AVERAGE" and len(row) > 3 and row[3].startswith("Average of coverage_1_to_2:"):
                                try:
                                    value_str = row[3].split(":")[1].strip()
                                    coverage_value = float(value_str)
                                    all_data[metric_type][method][model_base][approach][run] = coverage_value
                                    break
                                except (ValueError, IndexError, TypeError) as e:
                                    print(f"      Error parsing average value in: {file_path}. Error: {e}")
                except Exception as e:
                    print(f"    Error reading file {file_path}: {e}")

                if not found_coverage:
                    print(f"      No per-file coverage_1_to_2 values found in: {file_path}")


def compute_a12(our, base):
    if not our or not base: return 0
    count = ties = 0
    for o in our:
        for b in base:
            if o > b: count += 1
            elif o == b: ties += 1
    total = len(our) * len(base)
    return (count + 0.5 * ties) / total if total > 0 else 0

# --- 2. Summary Report ---
def create_combined_summary_report(all_data, methods_union):
    base_dir = f"../../Results/{APPROACHES[0]}"
    os.makedirs(base_dir, exist_ok=True)
    output_filename = os.path.join(base_dir, "Summary_Integrated_llm_as_judge.csv")

    with open(output_filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # Header
        header1 = ["Metric", "Model"]
        for approach in APPROACHES:
            header1.extend([f"{approach} run{r}" for r in RUNS])
        header1.extend(["Average", "Std Dev"])
        writer.writerow(header1)

        # Write all available data
        for method in sorted(methods_union):
            writer.writerow([])
            writer.writerow([f"METHOD: {method}"] + [""] * (len(header1) - 1))

            for model in MODELS:
                for metric_type in METRIC_TYPES:
                    metric_data = all_data.get(metric_type, {}).get(method, {}).get(model, {})
                    if not metric_data:
                        continue

                    data_cells = []
                    numerical_values = []
                    for approach in APPROACHES:
                        for run in RUNS:
                            value = metric_data.get(approach, {}).get(run, None)
                            if value is not None:
                                formatted_value = round(value * 100, 2)
                                data_cells.append(f"{formatted_value:.2f}")
                                numerical_values.append(formatted_value)
                            else:
                                data_cells.append("N/A")

                    if not numerical_values:
                        continue

                    avg = round(statistics.mean(numerical_values), 2)
                    std_dev = round(statistics.stdev(numerical_values), 2) if len(numerical_values) > 1 else "N/A"

                    row = [f"{model}-{metric_type}", model] + data_cells + [avg, std_dev]
                    writer.writerow(row)

    print(f"Successfully created summary file: {output_filename}")



def stat_test(all_data, all_data_per_file, methods_union, MODELS, m1, m2, RQ, out_prefix=""):
    for method in sorted(methods_union):
        for metric_type in METRIC_TYPES:
            stats_records = []
            vals_base_all = []
            vals_our_all = []
            file_pairs = []
            stats_path = f"./{RQ} copy/L-Match/{method}_{metric_type}_{MODELS[0]}_Stats_{m1}_vs_{m2}.csv"
            for model2 in MODELS:
                for run in RUNS:
                    base_files = all_data_per_file[metric_type][method][model2][m2].get(run, {}) if run in all_data_per_file[metric_type][method][model2][m2] else all_data_per_file[metric_type][method][model2][m2].get(run, {})
                    our_files = all_data_per_file[metric_type][method][model2][m1].get(run, {}) if run in all_data_per_file[metric_type][method][model2][m1] else all_data_per_file[metric_type][method][model2][m1].get(run, {})
                    common_files = set(base_files.keys()) & set(our_files.keys())
                    for file_id in sorted(common_files):
                        vals_base_all.append(base_files[file_id] * 100)
                        vals_our_all.append(our_files[file_id] * 100)
                        file_pairs.append(file_id)
            if vals_base_all and vals_our_all:
                try:
                    if len(vals_base_all) == len(vals_our_all):
                        stat, p = wilcoxon(vals_our_all, vals_base_all)
                        test_used = "Wilcoxon (paired, per-file)"
                    else:
                        stat, p, test_used = np.nan, np.nan, "Unmatched pairs"
                except ValueError:
                    stat, p, test_used = np.nan, np.nan, "Error"
                a12 = compute_a12(vals_our_all, vals_base_all)
            else:
                stat, p, a12, test_used = np.nan, np.nan, np.nan, "N/A"
            stats_records.append({
                "Method": method,
                "Metric": metric_type,
                "Models Combined": ", ".join(MODELS),
                "Test": test_used,
                "p_value": p,
                "A12": a12,
                "NumPairs": len(file_pairs)
            })
            df_stats = pd.DataFrame(stats_records)
            df_stats.to_csv(stats_path, index=False)
            print(f"Saved stats: {stats_path}")

# --- Pair definitions and mapping ---
group_1_pairs = [
    ("llm-llm", "baseline"),
    ("alg-llm", "baseline"),
    ("llm-na", "baseline"),
    ("alg-na", "baseline"),
    ("alg-na", "llm-na")
]
group_2_pairs = [
    ("alg-llm", "llm-llm"),
    ("alg-na", "llm-llm"),
    ("alg-na", "alg-llm"),
    ("llm-na", "llm-llm"),
    ("llm-na", "alg-llm")
]

# Map short names to full approach names
industry_map = {
    "baseline": "Industry-Baseline",
    "alg-llm": "Industry-LADEX-ALG-LLM",
    "alg-na": "Industry-LADEX-ALG-NA",
    "llm-llm": "Industry-LADEX-LLM-LLM",
    "llm-na": "Industry-LADEX-LLM-NA"
}
paged_map = {
    "baseline": "Public-Baseline",
    "alg-llm": "Public-LADEX-ALG-LLM",
    "alg-na": "Public-LADEX-ALG-NA",
    "llm-llm": "Public-LADEX-LLM-LLM",
    "llm-na": "Public-LADEX-LLM-NA"
}

# --- Run all pairs for Industry and Paged ---
industry_models = ["O4Mini", "gpt41mini"]
paged_models = ["O4Mini", "gpt41mini", "local"]

for group, pairs, approach_map, models, rq in [
    ("industry_group1", group_1_pairs, industry_map, industry_models, "RQ5"),
    ("industry_group2", group_2_pairs, industry_map, industry_models, "RQ5"),
    ("paged_group1", group_1_pairs, paged_map, paged_models, "RQ5"),
    ("paged_group2", group_2_pairs, paged_map, paged_models, "RQ5"),
]:
    for m1_short, m2_short in pairs:
        m1 = approach_map[m1_short]
        m2 = approach_map[m2_short]
        out_prefix = f"{group}_{m1_short}_vs_{m2_short}_"
        print(f"\nRunning stat test for {group}: {m1} vs {m2} with MODELS={models}")
        stat_test(all_data, all_data_per_file, methods_union, [models[0]], m1, m2, rq, out_prefix=out_prefix)
        if len(models) > 1:
            for model in models[1:]:
                stat_test(all_data, all_data_per_file, methods_union, [model], m1, m2, rq, out_prefix=out_prefix)
