import pandas as pd
import os

files = {
    'L-Match': './RQ2-RQ3-RQ4 Statistical Tests/L-Match/results_with_power.csv',
    'B-Match': './RQ2-RQ3-RQ4 Statistical Tests/B-Match/results_with_power.csv'
}

all_dfs = []

for match_type, path in files.items():
    if not os.path.exists(path):
        print(f"File not found: {path}\n")
        continue

    # Load your updated results file
    df = pd.read_csv(path)
    
    # Normalize column names between L-Match and B-Match formats
    if 'Comparison' not in df.columns and 'file' in df.columns:
        df['Comparison'] = df['file']
    
    if 'p-value' not in df.columns:
        if 'p_value' in df.columns:
            df['p-value'] = df['p_value']
        elif 'p_value_BH' in df.columns:
            df['p-value'] = df['p_value_BH']
            
    df['Match_Type'] = match_type
    all_dfs.append(df)

if not all_dfs:
    print("No data files found.")
    exit()

combined_df = pd.concat(all_dfs, ignore_index=True)

print(f"==================================================")
print(f"            Combined Results (L-Match + B-Match) ")
print(f"==================================================")

# Small effects are typically 0.56 <= A12 < 0.64 (or 0.36 < A12 <= 0.44 for negative effects)
# We use .abs() to catch both positive and negative small effects
# Shift A12 by 0.5 to measure distance from the 'negligible' center
combined_df['A12_dist'] = (combined_df['A12'] - 0.5).abs()
small_min = 0.06  # 0.5 + 0.06 = 0.56
small_max = 0.14  # 0.5 + 0.14 = 0.64

# Filter for Small Effects
small_effects = combined_df[(combined_df['A12_dist'] >= small_min) & (combined_df['A12_dist'] < small_max)].copy()

# Split by Dataset for clarity
small_effects['Comparison'] = small_effects['Comparison'].astype(str)
paged_small = small_effects[small_effects['Comparison'].str.contains("Public")]
industry_small = small_effects[small_effects['Comparison'].str.contains("Industry")]

print("--- Analysis of Small Effect Sizes (0.56 <= A12 < 0.64) ---")

if not paged_small.empty:
    avg_paged_power = paged_small['Power'].mean()
    sig_paged = paged_small[paged_small['p-value'] < 0.05]
    print(f"\nPAGED DATASET (N=1000):")
    print(f"  - Found {len(paged_small)} comparisons with small effects.")
    print(f"  - Average Power for these: {avg_paged_power:.4f}")
    print(f"  - Number of these that are Statistically Significant (p < 0.05): {len(sig_paged)}")
    if not sig_paged.empty:
        print(f"  - Example Significant Row: {sig_paged.iloc[0]['Comparison']} (Type={sig_paged.iloc[0]['Match_Type']}, p={sig_paged.iloc[0]['p-value']})")
else:
    print("\nPAGED DATASET: No small effects found in this specific range.")

if not industry_small.empty:
    avg_industry_power = industry_small['Power'].mean()
    sig_industry = industry_small[industry_small['p-value'] < 0.05]
    print(f"\nINDUSTRY DATASET (N=100):")
    print(f"  - Found {len(industry_small)} comparisons with small effects.")
    print(f"  - Average Power for these: {avg_industry_power:.4f}")
    print(f"  - Number of these that are Statistically Significant (p < 0.05): {len(sig_industry)}")
    if not sig_industry.empty:
        print(f"  - Example Significant Row: {sig_industry.iloc[0]['Comparison']} (Type={sig_industry.iloc[0]['Match_Type']}, p={sig_industry.iloc[0]['p-value']})")
else:
    print("\nINDUSTRY DATASET: No small effects found in this specific range.")

out_file = './RQ2-RQ3-RQ4 Statistical Tests/Small_Effects.csv'
small_effects.to_csv(out_file, index=False)
print(f"\nSaved combined small effects subset to {out_file}\n")