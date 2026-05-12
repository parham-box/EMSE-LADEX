import os   
import csv
from collections import defaultdict
import pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu
import re


# --- Configuration ---
# (No hardcoded approaches; all pairs handled below)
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
paged_map = {
    "baseline": "Industry-Baseline",
    "alg-llm": "Industry-LADEX-ALG-LLM",
    "alg-na": "Industry-LADEX-ALG-NA",
    "llm-llm": "Industry-LADEX-LLM-LLM",
    "llm-na": "Industry-LADEX-LLM-NA"
}

industry_models = ["O4Mini", "gpt41mini"]
paged_models = ["O4Mini", "gpt41mini", "local"]
MODELS = list(sorted(set(industry_models + paged_models)))
RUNS = range(1, 6)
THRESHOLDS_ORDER = ["no"]
METRIC_TYPES = ["Completeness", "Correctness"]

METHOD_CONFIG = {
    "Completeness": {
        "METHOD": "gt",
        "DIRECTION": "GT_vs_GEN"
    },
    "Correctness": {
        "METHOD": "gen",
        "DIRECTION": "GEN_vs_GT"
    }
}

# --- Data Storage ---
def nested_dict():
    return defaultdict(nested_dict)

avg_data = nested_dict()
raw_data_by_id = nested_dict()
methods_by_direction = defaultdict(set)


# --- 1. Data Extraction and Parsing ---
# Dynamically collect all approaches from group pairs
all_approaches = set()
for pairs, approach_map in [
    (group_1_pairs, paged_map),
    (group_2_pairs, paged_map),
]:
    for m1_short, m2_short in pairs:
        all_approaches.add(approach_map[m1_short])
        all_approaches.add(approach_map[m2_short])

print("Starting data extraction...")
for approach in sorted(all_approaches):
    print(f"  Processing Approach: {approach}")
    for model_base in MODELS:
        for run in RUNS:
            model_run_prefix = f"{model_base}-{run}"
            base_dir = f"./Results/{approach}/{model_run_prefix}"
            results_dir = os.path.join(base_dir, "results")

            if not os.path.isdir(results_dir): continue
            subdir_path = results_dir
            for fname in os.listdir(subdir_path):
                if not fname.endswith(".csv"): continue
                # Check if file matches either method
                if not any(METHOD_CONFIG[metric]["METHOD"] in fname for metric in METRIC_TYPES): continue
                is_gt_vs_gen = "_gt" in fname
                direction = "GT_vs_GEN" if is_gt_vs_gen else "GEN_vs_GT"
                # Determine which metric this file corresponds to
                for metric_type, config in METHOD_CONFIG.items():
                    if config["METHOD"] in fname and config["DIRECTION"] == direction:
                        methods_by_direction[direction].add(config["METHOD"])
                        file_path = os.path.join(subdir_path, fname)
                        with open(file_path, "r", encoding="utf-8") as f:
                            reader = csv.reader(f)
                            try:
                                header = next(reader)
                            except StopIteration: continue

                            column_map = {}
                            for i, col_name in enumerate(header):
                                match = re.search(r'\((thr\s(.*?))\)', col_name)
                                if not match: continue
                                threshold = match.group(2)
                                metric_name = ""
                                if "Coverage1" in col_name:
                                    metric_name = "Completeness" if is_gt_vs_gen else "Correctness"
                                elif "Coverage2" in col_name:
                                    metric_name = "Correctness" if is_gt_vs_gen else "Completeness"
                                if metric_name == metric_type:  # Only store data for the matching metric
                                    column_map[i] = {'metric': metric_name, 'threshold': threshold}

                            for row in reader:
                                if not row or not row[0]: continue

                                # Store data for Tests 1 & 2
                                if row[0].startswith("Average thr"):
                                    parts = row[0].split(",") + row[1:]
                                    threshold = parts[0].replace("Average thr ", "")
                                    C1, C2 = float(parts[1]), float(parts[2])
                                    comp, corr = (C1, C2) if is_gt_vs_gen else (C2, C1)
                                    if metric_type == "Completeness":
                                        avg_data[direction]["Completeness"][config["METHOD"]][threshold][model_base][approach][run] = comp
                                    elif metric_type == "Correctness":
                                        avg_data[direction]["Correctness"][config["METHOD"]][threshold][model_base][approach][run] = corr
                                # Store data for Tests 3 & 4
                                elif row[0].replace('.', '', 1).isdigit():
                                    file_id = row[0]
                                    for col_idx, mapping in column_map.items():
                                        try:
                                            value = float(row[col_idx])
                                            metric = mapping['metric']
                                            threshold = mapping['threshold']
                                            if metric == metric_type:
                                                raw_data_by_id[direction][metric][config["METHOD"]][threshold][model_base][approach][run][file_id] = value
                                        except (ValueError, IndexError): continue

print("Data extraction complete.")
print("-" * 30)

# --- A12 Computation Function ---
def compute_a12(our, base):
    if not our or not base: return 0
    count = ties = 0
    for o in our:
        for b in base:
            if o > b: count += 1
            elif o == b: ties += 1
    total = len(our) * len(base)
    return (count + 0.5 * ties) / total if total > 0 else 0

# --- Rounding Function ---
def sround(value):
    if isinstance(value, str):  # Handle 'N/A' case
        return value
    if abs(value) < 0.01:
        # Convert to string to find first non-zero digit
        str_val = f"{value:.10f}".rstrip('0')
        decimal_part = str_val.split('.')[1] if '.' in str_val else ''
        for i, digit in enumerate(decimal_part):
            if digit != '0':
                # Round to the position of the first non-zero digit
                return round(value, i + 1)
        return value  # Return as is if no non-zero digit found
    return round(value, 2)

# --- Statistical Analysis Function ---

def perform_statistical_analysis_per_file(output_filename, approach_a, approach_b, MODELS, metric_types=METRIC_TYPES, thresholds=THRESHOLDS_ORDER):
    stat_rows = []
    for metric_type in metric_types:
        METHOD = METHOD_CONFIG[metric_type]["METHOD"]
        DIRECTION = METHOD_CONFIG[metric_type]["DIRECTION"]
        for threshold in thresholds:
            our_vals, base_vals = [], []
            for model in MODELS:
                for run in RUNS:
                    our_files = raw_data_by_id[DIRECTION][metric_type][METHOD][threshold][model][approach_a].get(run, {})
                    base_files = raw_data_by_id[DIRECTION][metric_type][METHOD][threshold][model][approach_b].get(run, {})
                    common_files = set(our_files.keys()) & set(base_files.keys())
                    for file_id in sorted(common_files):
                        our_vals.append(our_files[file_id])
                        base_vals.append(base_files[file_id])
            if our_vals and base_vals:
                try:
                    if len(our_vals) == len(base_vals):
                        stat, p = wilcoxon(our_vals, base_vals)
                        test_used = "Wilcoxon (Paired, per-file)"
                    else:
                        stat, p, test_used = None, None, "Unmatched pairs"
                except ValueError:
                    stat, p, test_used = None, None, "Error"
                a12 = compute_a12(our_vals, base_vals)
                stat_rows.append({
                    'Metric': metric_type,
                    'Threshold': threshold, 'Comparison': f"{approach_a} vs {approach_b}",
                    'Test': test_used, 'p-value': sround(p) if p is not None else 'N/A', 'A12': sround(a12), 'N': len(our_vals)
                })

    # --- Save Results to CSV ---
    if not stat_rows:
        print("No statistical results were generated. Check data extraction.")
        return
    stat_df = pd.DataFrame(stat_rows)
    column_order = ['Metric', 'Threshold', 'Comparison', 'Test', 'p-value', 'A12']
    stat_df = stat_df[[col for col in column_order if col in stat_df.columns]]
    output_dir = os.path.dirname(output_filename)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    stat_df.to_csv(output_filename, index=False)
    print(f"Saved statistical results to {output_filename}")


# --- Pair definitions and mapping ---

# --- Run all pairs for Paged (Public) ---
for group, pairs, approach_map, models, rq in [
    ("paged_group1", group_1_pairs, paged_map, paged_models, "RQ5"),
    ("paged_group2", group_2_pairs, paged_map, paged_models, "RQ5"),
]:
    for m1_short, m2_short in pairs:
        m1 = approach_map[m1_short]
        m2 = approach_map[m2_short]
        out_prefix = f"{group}_{m1_short}_vs_{m2_short}_"
        print(f"\nRunning stat test for {group}: {m1} vs {m2} with MODELS={models}")
        perform_statistical_analysis_per_file(f"RQ5 copy/B-Match/{out_prefix}{m1}-vs-{m2}-{models[0]}.csv", m1, m2, [models[0]])
        if len(models) > 1:
            for model in models[1:]:
                perform_statistical_analysis_per_file(f"RQ5 copy/B-Match/{out_prefix}{m1}-vs-{m2}-{model}.csv", m1, m2, [model])

print("-" * 30)
print("Processing finished.")