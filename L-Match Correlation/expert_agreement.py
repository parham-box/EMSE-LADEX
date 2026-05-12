import os
import json
import csv


def normalize_pair(pair):
    a = str(pair[0]).strip()
    b = str(pair[1]).strip()
    return (a, b)


def compare_lists(list1, list2):
    s1 = {normalize_pair(p) for p in list1}
    s2 = {normalize_pair(p) for p in list2}
    both = s1 & s2
    only1 = s1 - s2
    only2 = s2 - s1
    union = s1 | s2
    return both, only1, only2, union


def as_sorted_lists(pairs):
    return [list(pair) for pair in sorted(pairs)]


def cohen_kappa_from_counts(both_count, only1_count, only2_count, total_possible_pairs):
    if total_possible_pairs <= 0:
        return 0.0

    a = both_count
    b = only1_count
    c = only2_count
    d = total_possible_pairs - (a + b + c)
    if d < 0:
        d = 0
        total_possible_pairs = a + b + c
    p_o = (a + d) / total_possible_pairs

    p1_yes = (a + b) / total_possible_pairs
    p1_no  = (c + d) / total_possible_pairs
    p2_yes = (a + c) / total_possible_pairs
    p2_no  = (b + d) / total_possible_pairs

    p_e = (p1_yes * p2_yes) + (p1_no * p2_no)

    if p_e >= 1.0:
        return 0.0

    return (p_o - p_e) / (1.0 - p_e)

def build_agreement_payload(both_gt_to_gen, both_gen_to_gt):
    return {
        'gt_to_gen': as_sorted_lists(both_gt_to_gen),
        'gen_to_gt': as_sorted_lists(both_gen_to_gt),
    }


def build_unique_payload(only_gt_to_gen, only_gen_to_gt):
    return {
        'gt_to_gen': as_sorted_lists(only_gt_to_gen),
        'gen_to_gt': as_sorted_lists(only_gen_to_gt),
    }


def save_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def process_dataset(keyword):
    summary_rows = []
    details = {}
    agreement_outputs = {}
    unique_outputs = {}

    dir1 = os.path.join("Human-Matchings-1", keyword)
    dir2 = os.path.join("Human-Matchings-2", keyword)
    agreement_dir = os.path.join("Human-Matchings-Agreement", keyword)

    if not os.path.isdir(dir1) and not os.path.isdir(dir2):
        print(f"No human-matching directories found for dataset: {keyword}")
        return summary_rows, details, agreement_outputs, unique_outputs

    os.makedirs(agreement_dir, exist_ok=True)

    files = []
    if os.path.isdir(dir1):
        files = [f for f in os.listdir(dir1) if f.endswith('.json')]
    files = sorted(files, key=lambda x: int(x.split('.')[0]))

    print(f"\nProcessing dataset: {keyword} — found {len(files)} files in Human-Matchings-1")

    for fname in files:
        base = fname.replace('.json', '')
        p1 = os.path.join(dir1, fname)
        p2 = os.path.join(dir2, fname)

        if not os.path.exists(p1):
            print(f"Skipping {base}: missing {p1}")
            continue
        if not os.path.exists(p2):
            print(f"Skipping {base}: missing {p2} in Human-Matchings-2")
            continue

        with open(p1, 'r') as f:
            h1 = json.load(f)
        with open(p2, 'r') as f:
            h2 = json.load(f)

        for direction in ['gt_to_gen', 'gen_to_gt']:
            list1 = h1.get(direction, [])
            list2 = h2.get(direction, [])
            both, only1, only2, union = compare_lists(list1, list2)

            unique_left = {p[0] for p in union}
            unique_right = {p[1] for p in union}
            total_possible_pairs = len(unique_left) * len(unique_right)

            # Fallback if both lists are completely empty
            if total_possible_pairs == 0:
                total_possible_pairs = len(union)

            kappa_score = cohen_kappa_from_counts(
                len(both), len(only1), len(only2), total_possible_pairs
            )

            row = {
                'Dataset': keyword,
                'File': base,
                'Direction': direction,
                'BothCount': len(both),
                'Only1Count': len(only1),
                'Only2Count': len(only2),
                'UnionCount': len(union),
                'OnlyTotal': len(only1) + len(only2),
                'TotalPossible': total_possible_pairs,
                'CohenKappa': kappa_score,
            }

            summary_rows.append(row)
            # store detailed disagreements (only1 and only2)
            key = f"{base}__{direction}"
            details[key] = {
                'both': [list(p) for p in sorted(both)],
                'only_in_1': [list(p) for p in sorted(only1)],
                'only_in_2': [list(p) for p in sorted(only2)]
            }

            agreement_outputs[base] = agreement_outputs.get(base, {})
            unique_outputs[base] = unique_outputs.get(base, {})
            agreement_outputs[base][direction] = both
            unique_outputs[base][direction] = only1 | only2

        agreement_path = os.path.join(agreement_dir, fname)
        unique_path = os.path.join(agreement_dir, f"{base}_unique.json")
        save_json(
            agreement_path,
            build_agreement_payload(
                agreement_outputs[base].get('gt_to_gen', set()),
                agreement_outputs[base].get('gen_to_gt', set()),
            ),
        )
        save_json(
            unique_path,
            build_unique_payload(
                unique_outputs[base].get('gt_to_gen', set()),
                unique_outputs[base].get('gen_to_gt', set()),
            ),
        )

    return summary_rows, details, agreement_outputs, unique_outputs

def aggregate_summary(rows):
    agg = {
        'BothCount': 0,
        'Only1Count': 0,
        'Only2Count': 0,
        'UnionCount': 0,
        'OnlyTotal': 0,
        'TotalPossible': 0,
        'CohenKappa': 0.0,
        'Rows': len(rows)
    }
    for r in rows:
        agg['BothCount'] += r['BothCount']
        agg['Only1Count'] += r['Only1Count']
        agg['Only2Count'] += r['Only2Count']
        agg['UnionCount'] += r['UnionCount']
        agg['OnlyTotal'] += r['OnlyTotal']
        agg['TotalPossible'] += r.get('TotalPossible', r['UnionCount'])

    # Calculate combined Kappa using the aggregated Total Possible Pairs
    agg['CohenKappa'] = cohen_kappa_from_counts(
        agg['BothCount'], agg['Only1Count'], agg['Only2Count'], agg['TotalPossible']
    )

    return agg

def save_summary_csv(path, rows):
    if not rows:
        print('No summary rows to save.')
        return
        
    # Updated keys list to include missing fields
    keys = [
        'Dataset',
        'File',
        'Direction',
        'BothCount',
        'Only1Count',
        'Only2Count',
        'UnionCount',
        'OnlyTotal',
        'TotalPossible', # Added missing key
        'CohenKappa',
        'Rows'           # Added because aggregate_summary generates this
    ]
    
    with open(path, 'w', newline='') as f:
        # extrasaction='ignore' prevents crashes if a dictionary has extra keys not in 'keys'
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

def save_details_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


if __name__ == '__main__':
    all_summary = []
    all_details = {}

    for dataset in ['Industry', 'Paged']:
        rows, details, _, _ = process_dataset(dataset)
        all_summary.extend(rows)
        all_details[dataset] = details

    # per-dataset aggregates
    industry_rows = [r for r in all_summary if r['Dataset'] == 'Industry']
    paged_rows = [r for r in all_summary if r['Dataset'] == 'Paged']

    industry_agg = aggregate_summary(industry_rows)
    paged_agg = aggregate_summary(paged_rows)

    print('\nAggregated results:')
    print('Industry:', industry_agg)
    print('Paged:', paged_agg)

    # Overall agreement statements
    def agreement_statement(name, agg):
        both = agg.get('BothCount', 0)
        total = agg.get('UnionCount', 0)
        pct = (both / total * 100) if total > 0 else 0
        kappa = agg.get('CohenKappa', 0.0)
        return f"{name}: Out of {total} pairs, {both} agreed ({pct:.1f}%), Cohen's kappa = {kappa:.3f}."

    print('\n' + agreement_statement('Industry', industry_agg))
    print(agreement_statement('Paged', paged_agg))
    all_summary1 = []
    industry_csv_row = {
        'Dataset': 'Industry',
        'File': 'AGGREGATE',
        'Direction': 'ALL',
        **industry_agg
    }
    
    paged_csv_row = {
        'Dataset': 'Paged',
        'File': 'AGGREGATE',
        'Direction': 'ALL',
        **paged_agg
    }
    all_summary1.append(industry_csv_row)
    all_summary1.append(paged_csv_row)

    # 3. Pass the combined list to the save function
    save_summary_csv('./expert_agreement.csv', all_summary1) 
    print('\nSaved expert_agreement.csv')
