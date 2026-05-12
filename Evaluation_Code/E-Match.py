import csv
from collections import defaultdict, deque
import os 

def build_chart(csv_text):
    reader = csv.DictReader(line for line in csv_text.strip().splitlines() if not line.startswith("#"))
    graph, node_data, children = defaultdict(list), {}, set()
    for row in reader:
        nid = row["id"].strip()
        node_data[nid] = {
            "name": row["name"].strip(),
            "type": row["type"].strip()
        }
        for p in row["parent"].split(","):
            p = p.strip()
            if not p:
                continue
            graph[p].append((nid, row["transition_label"].strip()))
            children.add(nid)
    roots = list(set(node_data) - children)
    root = roots[0] if roots else None
    total_edges = sum(len(v) for v in graph.values())
    return graph, node_data, root, total_edges

def merge_nodes(graph, node_data):
    rev = defaultdict(list)
    for u, outs in graph.items():
        for v, lab in outs:
            rev[v].append((u, lab))

    in_deg  = {n: len(rev.get(n, [])) for n in node_data}
    out_deg = {n: len(graph.get(n, [])) for n in node_data}

    linear = {n for n in node_data if in_deg[n] <= 1 and out_deg[n] <= 1}

    visited = set()
    chains  = []

    # Extract maximal chains
    for n in node_data:
        if n not in linear or n in visited:
            continue

        # Walk backward to chain start
        cur = n
        while True:
            preds = [p for (p, _) in rev.get(cur, []) if p in linear]
            if len(preds) == 1:
                cur = preds[0]
            else:
                break

        # Walk forward to build the full chain
        chain = []
        while cur in linear and cur not in visited:
            visited.add(cur)
            chain.append(cur)
            succs = [c for (c, _) in graph.get(cur, []) if c in linear]
            if len(succs) == 1:
                cur = succs[0]
            else:
                break

        chains.append(chain)

    # Anything never visited is either non-linear or isolated node
    for n in node_data:
        if n not in visited:
            chains.append([n])

    # Build new nodes and a map old→new
    old2new       = {}
    new_node_data = {}
    for chain in chains:
        if len(chain) == 1:
            nid = chain[0]
            new_node_data[nid] = node_data[nid].copy()
            new_node_data[nid]["original_ids"] = [nid]
        else:
            nid = "_".join(chain)
            name_parts = []
            for i, node in enumerate(chain):
                name_parts.append(node_data[node]["name"])
                if i < len(chain) - 1:
                    next_node = chain[i + 1]
                    for tgt, lab in graph[node]:
                        if tgt == next_node and lab:
                            name_parts.append(f"{lab}")
                            break
            merged_name = " / ".join(name_parts)
            merged_type = node_data[chain[-1]]["type"]
            new_node_data[nid] = {
                "name": merged_name,
                "type": merged_type,
                "original_ids": chain
            }
        for old in chain:
            old2new[old] = nid

    # Rebuild graph skipping old nodes
    new_graph = defaultdict(list)
    for u, outs in graph.items():
        u2 = old2new[u]
        for v, lab in outs:
            v2 = old2new[v]
            if u2 != v2:
                new_graph[u2].append((v2, lab))

    # Deduplicate multiple edges
    for u, outs in new_graph.items():
        seen = set()
        unique = []
        for v, lab in outs:
            key = (v, lab)
            if key not in seen:
                seen.add(key)
                unique.append((v, lab))
        new_graph[u] = unique

    return new_graph, new_node_data

def evaluate_strict_one_to_many(csv1, csv2):
    # 1) Build charts
    g1, nd1, r1, _ = build_chart(csv1)
    g2, nd2, r2, _ = build_chart(csv2)
    g1, nd1 = merge_nodes(g1, nd1)
    g2, nd2 = merge_nodes(g2, nd2)

    # Check structural constraints
    from StructuralConstraintEvaluation import StructuralConstraintEvaluation

    sc1 = StructuralConstraintEvaluation(g1, nd1, r1)
    sc2 = StructuralConstraintEvaluation(g2, nd2, r2)

    violations1 = [k for k,v in sc1.validate().items() if k.startswith("C") and v is False]
    violations2 = [k for k,v in sc2.validate().items() if k.startswith("C") and v is False]

    if violations1 or violations2:
        return {
            "coverage_1_to_2": 0,
            "coverage_2_to_1": 0,
            "accept1": 0,
            "accept2": 0,
            "total1": len(nd1),
            "total2": len(nd2),
            "coverage": 0,
            "aggregated_semantic": 0,
            "final_score": 0,
            "sem_scores": [],
            "unmatched_nodes_chart1": [{"id": n, "name": nd1[n]["name"]} for n in nd1],
            "unmatched_nodes_chart2": [{"id": n, "name": nd2[n]["name"]} for n in nd2],
        }

    # Recompute roots from the pruned node_data / graph
    children1 = {v for outs in g1.values() for (v, _) in outs}
    roots1 = [n for n in nd1 if n not in children1]
    r1 = roots1[0] if roots1 else None
    children2 = {v for outs in g2.values() for (v, _) in outs}
    roots2 = [n for n in nd2 if n not in children2]
    r2 = roots2[0] if roots2 else None

    def node_is_strict_match(a, b):
        return nd1[a]["name"] == nd2[b]["name"] and nd1[a]["type"] == nd2[b]["type"]

    # Prepare data structures
    all_matches = []
    visited = set()
    queue = deque()

    # Initial root handling with strict match
    if r1 is not None and r2 is not None:
        if node_is_strict_match(r1, r2):
            queue.append((r1, r2, 1.0))

    # BFS with strict matching
    while queue:
        u1, u2, score = queue.popleft()
        if (u1, u2) in visited:
            continue
        visited.add((u1, u2))
        all_matches.append((u1, u2, score))

        outs1 = g1.get(u1, [])
        outs2 = g2.get(u2, [])

        used_outs2 = set()
        for (v1, lab1) in outs1:
            for j, (v2, lab2) in enumerate(outs2):
                if j in used_outs2:
                    continue
                if lab1 == lab2 and node_is_strict_match(v1, v2):
                    queue.append((v1, v2, 1.0))
                    used_outs2.add(j)
                    break

    sem_scores = [score for (_, _, score) in all_matches]
    matched1 = {u1 for (u1, _, _) in all_matches}
    matched2 = {u2 for (_, u2, _) in all_matches}

    # Unmatched
    unmatched1 = [{"id": n, "name": nd1[n]["name"]} for n in nd1 if n not in matched1]
    unmatched2 = [{"id": n, "name": nd2[n]["name"]} for n in nd2 if n not in matched2]

    # Metrics
    accept1 = len(matched1)
    accept2 = len(matched2)
    cov1 = accept1 / len(nd1) if len(nd1) > 0 else 0
    cov2 = accept2 / len(nd2) if len(nd2) > 0 else 0
    coverage = 0.5 * (cov1 + cov2)
    agg_sem = (sum(sem_scores) / len(sem_scores)) if sem_scores else 0
    final_score = (coverage + agg_sem) / 2

    return {
        "coverage_1_to_2": cov1,
        "coverage_2_to_1": cov2,
        "accept1": accept1,
        "accept2": accept2,
        "total1": len(nd1),
        "total2": len(nd2),
        "coverage": coverage,
        "aggregated_semantic": agg_sem,
        "final_score": final_score,
        "sem_scores": str(sem_scores),
        "unmatched_nodes_chart1": unmatched1,
        "unmatched_nodes_chart2": unmatched2
    }

def eval_metrics(gt_path, gen_path):
    """Evaluate a ground truth chart against a generated chart using strict matching."""
    with open(gt_path, "r", encoding="utf-8") as f:
        gt_file = f.read()
    with open(gen_path, "r", encoding="utf-8") as f:
        gen_file = f.read()
    file_id = os.path.basename(gt_path)[:-7]
    print(f"Processing {file_id}: {gt_path} vs {gen_path}")
    metrics = {}
    try:
        strict_result = evaluate_strict_one_to_many(gt_file, gen_file)
    except Exception as e:
        print(f"Error processing {gt_path},{gen_path} with evaluate_strict_one_to_many: {e}")
        strict_result = {
            k: (0 if k != 'sem_scores' else []) for k in [
                'coverage_1_to_2', 'coverage_2_to_1', 'aggregated_semantic',
                'accept1', 'accept2', 'total1', 'total2', 'sem_scores'
            ]
        }
    metrics["evaluate_strict_one_to_many"] = {
        'coverage_1_to_2': strict_result['coverage_1_to_2'],
        'coverage_2_to_1': strict_result['coverage_2_to_1'],
        'avg_semsim': strict_result['aggregated_semantic'],
        'accept_1': strict_result['accept1'],
        'accept_2': strict_result['accept2'],
        'total_1': strict_result['total1'],
        'total_2': strict_result['total2'],
        'sem_scores': strict_result['sem_scores'],
    }
    return metrics

def batch_evaluation(gt_dir, gen_dir, output_prefix,di):
    gt_files = [f for f in os.listdir(gt_dir) if f.endswith(".txt")]
    eval_method =  "evaluate_strict_one_to_many"
    method_results = {eval_method: []}
    # Process each file pair
    for gt_file in gt_files:
        file_id = gt_file[:-4]
        gt_path = os.path.join(gt_dir, gt_file)
        gen_path = os.path.join(gen_dir, f"{file_id}.txt")
        if not os.path.exists(gen_path):
            print(f"Skipping missing generated file: {gen_path}")
            continue
        metrics = eval_metrics(gt_path, gen_path)
        m = metrics[eval_method]
        row = [
            file_id,
            m['coverage_1_to_2'], m['coverage_2_to_1'], m['avg_semsim'],
            m['accept_1'], m['accept_2'], m['total_1'], m['total_2'],
            m['sem_scores']
        ]
        method_results[eval_method].append(row)

    results_dir = f"{di}/strict_results"
    os.makedirs(results_dir, exist_ok=True)

    # Write separate CSV for each evaluation method
    output_csv = os.path.join(results_dir, f"{os.path.basename(output_prefix)}.csv")
    with open(output_csv, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        header = [
            "File ID",
            "Coverage1",
            "Coverage2",
            "Avg Match Score",
            "Matched 1",
            "Matched 2",
            "Total 1",
            "Total 2",
            "Match scores"
        ]
        writer.writerow(header)
        results = method_results[eval_method]
        for row in results:
            writer.writerow(row)
        writer.writerow([])
        cov1_vals = [row[1] for row in results]
        cov2_vals = [row[2] for row in results]
        sem_vals = [row[3] for row in results if row[3] != 0]
        avg_cov1 = sum(cov1_vals) / len(cov1_vals) if cov1_vals else 0
        avg_cov2 = sum(cov2_vals) / len(cov2_vals) if cov2_vals else 0
        avg_sem = sum(sem_vals) / len(sem_vals) if sem_vals else 0
        writer.writerow(["Average", avg_cov1, avg_cov2, avg_sem])
    print(f"Written evaluation for {eval_method} to {output_csv}")

if __name__ == "__main__":
    c = 'Industry'
    asdc = [f"{c}-Baseline", f"{c}-LADEX-ALG-LLM", f"{c}-LADEX-ALG-NA", f"{c}-LADEX-LLM-LLM", f"{c}-LADEX-LLM-NA"]
    avf = ["O4Mini-","gpt41mini-"]
    for acd in asdc:
        for cat in avf:
            for i in range(1,6):
                gt_dir = f"{c}_GT"
                gen_dir = f"{acd}/{cat}{i}"
                # GT vs GEN
                out_prefix = f"{gen_dir}_evaluation_results_gt_strict"
                batch_evaluation(gt_dir, gen_dir, out_prefix,gen_dir)
                # GEN vs GT
                out_prefix = f"{gen_dir}_evaluation_results_gen_strict"
                batch_evaluation(gen_dir, gt_dir, out_prefix,gen_dir)
