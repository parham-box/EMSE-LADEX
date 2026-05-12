import os
from dotenv import load_dotenv
import re
import csv
import io
import time
import json
from subprocess import *
from Prompts import (
    get_generate_prompt,
    get_refine_prompt,
    get_LADEX_ALG_LLM_prompt,
    get_csv_header,
)
import argparse
import importlib
import sys
from pathlib import Path
from collections import defaultdict
from csv import DictReader
from StructuralConstraintChecking import StructuralConstraintChecking
from openai import OpenAI
from CsvTransformation import csv_to_plantuml_final, csv_to_uml_xmi

load_dotenv(".env")
maxInt = sys.maxsize
csv.field_size_limit(maxInt)
_model = None

def set_model(name: str) -> None:
    global _model
    _model = importlib.import_module(name)
def call_llm_api(messages, model=None, max_tokens=2000, max_completion_tokens=None, temperature=0.0):
    global _model
    api_key = os.getenv("OPENAI_API_KEY")
    client_args = {"api_key": api_key}
    
    client = OpenAI(**client_args)

    model_name = _model

    try:
        request_args = {
            "model": model_name,
            "messages": messages
        }
        if max_completion_tokens is not None: #Reasoning LLM
            request_args["max_tokens"] = max_completion_tokens
        else: #instruction-following LLM
            request_args["max_tokens"] = max_tokens
            request_args["temperature"] = temperature

        response = client.chat.completions.create(**request_args)

        content = response.choices[0].message.content
        usage = getattr(response, "usage", {})

        return content, usage

    except Exception as e:
        print(f"Error calling LLM API: {str(e)}")
        raise

def generate_AD(procedure_text, verbose: bool = False):
    print(f"Generate Activity Diagram:\t Started")
    system_prompt = get_generate_prompt()
    user_prompt = f"Natural-Language description of the procedure:\n{procedure_text}\n\n"
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user",   "content": [{"type": "text", "text": user_prompt}]},
    ]
    
    start_time = time.time()
    response = call_llm_api(messages)
    end_time = time.time()
    response_text = extract_csv_from_response(response if isinstance(response, str) else response[0])
    
    if verbose:
        print(f"Generate_Activity Diagram - API Response:\n", response_text)
    print(f"Generate Activity Diagram:\t Finished")
    
    token_info = {} if isinstance(response, str) else response[1] if len(response) > 1 else {}
    return {
        "response": response_text,
        "metrics": {
            "duration": end_time - start_time,
            "tokens": token_info
        }
    }

def critique_AD(AD, procedure_text, verbose: bool = False):
    print(f"Critique Activity Diagram:\t Started")
    system_prompt = get_LADEX_ALG_LLM_prompt()
    user_prompt = (
        f"Natural-Language description of the procedure:\n{procedure_text}\n\n"
        f"Activity Diagram:\n{AD}\n\n"
    )
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user",   "content": [{"type": "text", "text": user_prompt}]},
    ]
    if verbose:
        print(f"critique_AD - Prompt:\n", messages)

    start_time = time.time()
    response = call_llm_api(messages)
    end_time = time.time()
    
    if verbose:
        print(f"critique_AD - API Response:\n", response)
    print(f"Critique Activity Diagram:\t Finished")
    
    token_info = {} if isinstance(response, str) else response[1] if len(response) > 1 else {}
    return {
        "response": response if isinstance(response, str) else response[0],
        "metrics": {
            "duration": end_time - start_time,
            "tokens": token_info
        }
    }

def refine_AD(AD, history, feedback, procedure_text, verbose: bool = False):
    print(f"Refine Activity Diagram:\t Started")
    system_prompt = get_refine_prompt(history)
    user_prompt = (
        f"Procedure:\n{procedure_text}\n\n"
        f"Existing Activity Diagram:\n{AD}\n\n"
        f"Feedback:\n{feedback}\n\n"
    )
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user",   "content": [{"type": "text", "text": user_prompt}]},
    ]
    if verbose:
        print(f"refine_activity_diagram_with_history - Prompt:\n", messages)

    start_time = time.time()
    response = call_llm_api(messages)
    end_time = time.time()
    response_text = extract_csv_from_response(response if isinstance(response, str) else response[0])
    
    if verbose:
        print(f"refine_activity_diagram_with_history - API Response:\n", response_text)
    print(f"Refine Activity Diagram:\t Finished")
    
    token_info = {} if isinstance(response, str) else response[1] if len(response) > 1 else {}
    return {
        "response": response_text,
        "metrics": {
            "duration": end_time - start_time,
            "tokens": token_info
        }
    }

def extract_score(response_text):
    match = re.search(r"Final Score\s*[:\-]?\s*(?:[\d+\s+]*=)?\s*(\d+)/10", response_text, re.IGNORECASE)
    return int(match.group(1)) if match else 0

def extract_csv_from_response(response_text):
    lines = response_text.splitlines()
    csv_lines = []
    for line in lines:
        if re.match(r'^\d+,', line.strip()):
            csv_lines.append(line)
        elif csv_lines:
            break
    return "\n".join(csv_lines) if csv_lines else None

def process_AD(AD):
    final_AD = re.sub(r' +', ' ', AD)
    final_AD = final_AD.replace("“", '').replace("”", '')
    final_AD, max_id = update_chart_ids(final_AD)
    id_state = [max_id]

    processed_chart = "\n".join(
        process_line(line)
        for line in final_AD.splitlines()
    )

    final_AD = get_csv_header() + processed_chart
    return final_AD

def build_AD(csv_text):
    # Parse CSV text and build graph
    reader = DictReader(
        line for line in csv_text.strip().splitlines() if not line.startswith("#")
    )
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

def process_procedure(procedure_text, verbose: bool = False):
    max_improvements = 5
    metrics = {
        "generate_calls": [],
        "score_calls": [],
        "improve_calls": []
    }

    while True:
        result = generate_AD(procedure_text, verbose=verbose)
        AD = result["response"]
        metrics["generate_calls"].append(result["metrics"])


        iteration = 0
        history = AD
        while iteration < max_improvements:
            iteration += 1
            if verbose:
                print(f"Activity Diagram iteration {iteration}...")
            
            flowchart_score_result = critique_AD(AD, procedure_text, verbose=verbose)
            score = extract_score(flowchart_score_result["response"])
            metrics["score_calls"].append(flowchart_score_result["metrics"])
            print(f"Activity Diagram score: {score}")

            # Validate the structure
            processed_AD = process_AD(AD)
            graph, node_data, root, _ = build_AD(processed_AD)
            validator = StructuralConstraintChecking(graph, node_data, root)
            validation_results = validator.validate()
            structural_issues = [key for key in ["C1", "C2", "C3", "C4", "C5", "C6"] if not validation_results[key]]
            # Check structural validity
            if score == 10 and not structural_issues:
                # fs = score
                if verbose:
                    print(f"Activity Diagram approved.")
                return AD, metrics
            
            feedback = "Alignment issues found:\n"
            feedback += flowchart_score_result["response"]
            if structural_issues:
                feedback += "\nStructural issues found:\n"
                for issue in structural_issues:
                    violating_ids = validation_results[issue + '_nodes']
                    explanation = ""

                    if issue == "C1":
                        explanation = "Only one start node is allowed."
                    elif issue == "C2":
                        explanation = "At least one end node is required."
                    elif issue == "C3":
                        explanation = "Start node must have no incoming transitions."
                    elif issue == "C4":
                        explanation = "End nodes must have no outgoing transitions."
                    elif issue == "C5":
                        explanation = "Decision nodes must have at least two unique outgoing labelled transitions."
                    elif issue == "C6":
                        explanation = "All nodes must be reachable from the start node."

                    feedback += f"- {explanation}\n"
                    feedback += f"  Violating nodes: {violating_ids}\n"

            new_result = refine_AD(
                AD, history, feedback, procedure_text, verbose=verbose
            )
            metrics["improve_calls"].append(new_result["metrics"])
            if new_result["response"] is not None and history is not None:
                history += "\n" + new_result["response"]
                AD = new_result["response"]
            else:
                iteration = max_improvements

        if verbose:
            print(f"Activity Diagram not approved after max improvements. Restarting...\n")

def process_line(line):
    reader = csv.reader(io.StringIO(line), skipinitialspace=True)
    fields = next(reader)
    # assets_path = find_assets_path(file_path)
    id_field = fields[0].strip().replace(",", " ")
    second_field = fields[1].strip().replace(",", " ")
    third_field = fields[2].strip().replace(",", " ")
    last_field = fields[-1].strip().replace(",", " ")    

    if len(fields) > 4:
        parents_fields = fields[3:-1]
    else:
        parents_fields = []
    
    parents_combined = ",".join(parents_fields)
    tokens = [token for token in re.split(r',', parents_combined) if token.strip()]
    digits_list = []
    for token in tokens:
        nums = re.findall(r'\d+', token)
        if nums:
            digits_list.append("".join(nums))
    parents_processed = ",".join(digits_list)
    
    def quote_if_needed(value):
        # Remove all existing double quotes
        value = value.replace('"', '')
        value = value.replace('\"', '')
        # Wrap with exactly two double quotes
        return f'"{value}"'

    second_field = quote_if_needed(second_field)
    third_field = quote_if_needed(third_field)
    parents_field = quote_if_needed(parents_processed)
    last_field = quote_if_needed(last_field)
    
    res = f"{id_field},{second_field},{third_field},{parents_field},{last_field}"
    return res

def update_chart_ids(AD):
    lines = AD.splitlines()
    records = list(csv.reader(lines))
    ID_IDX = 0
    PARENT_IDX = 3
    max_id = 0
    for row in records:
        id_str = row[ID_IDX]
        if id_str.isdigit():
            max_id = max(max_id, int(id_str))
    id_mapping = {}
    for row in records:
        original_id = row[ID_IDX]
        if not original_id.isdigit():
            max_id += 1
            new_id_str = str(max_id)
            id_mapping[original_id] = new_id_str
            row[ID_IDX] = new_id_str
    for row in records:
        parent_field = row[PARENT_IDX]
        if parent_field:
            for old_id, new_id in id_mapping.items():
                pattern = re.escape(old_id)
                parent_field = re.sub(pattern, new_id, parent_field)
            row[PARENT_IDX] = parent_field
    output = io.StringIO()
    writer = csv.writer(output, lineterminator='\n')
    writer.writerows(records)
    return output.getvalue(), max_id

def save_metrics(metrics, output_file):
    metrics_file = os.path.splitext(output_file)[0] + '_metrics.json'
    with open(metrics_file, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=4)
    print(f"Metrics saved to: {metrics_file}")

def generate_puml_and_xmi(csv_output_file):
    with open(csv_output_file, 'r', encoding='utf-8') as f:
        csv_text = f.read()

    puml_path = os.path.splitext(csv_output_file)[0] + ".puml"
    with open(puml_path, 'w', encoding='utf-8') as f:
        f.write(csv_to_plantuml_final(csv_text))

    xmi_path = os.path.splitext(csv_output_file)[0] + ".xmi"
    with open(xmi_path, 'w', encoding='utf-8') as f:
        f.write(csv_to_uml_xmi(csv_text))

def process_description(file_path, output_folder, model_output_folder, dataset, verbose=False):
    start_time = time.time()
    metrics = {
        "id": os.path.basename(str(file_path)),
        "total_duration": 0,
        "processed_procedures": []
    }
    
    with open(file_path, "r", encoding="utf-8") as f:
        p = f.read()
    procedure = p
    try:
        data = json.loads(p)
        if isinstance(data, list) and data and isinstance(data[0], dict) and "paragraph" in data[0]:
            procedure = data[0]["paragraph"]
    except json.JSONDecodeError:
        pass

    procedure_metrics = {
        "generate_calls": [],
        "score_calls": [],
        "improve_calls": [],
    }

    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(model_output_folder, exist_ok=True)
        
    final_AD, proc_metrics = process_procedure(procedure, verbose)

    procedure_metrics.update(proc_metrics)
    metrics["processed_procedures"].append(procedure_metrics)
    
    final_AD = re.sub(r' +', ' ', final_AD)
    final_AD = final_AD.replace("“", '').replace("”", '')
    final_AD, max_id = update_chart_ids(final_AD)
    id_state = [max_id]
    
    processed_chart = "\n".join(
        process_line(line)
        for line in final_AD.splitlines()
    )
    
    file_path_path = Path(file_path)
    relative_path = file_path_path.relative_to(dataset)
    output_file = os.path.join(model_output_folder, os.path.splitext(relative_path)[0] + '.txt')
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    final_AD = get_csv_header() + processed_chart
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(final_AD)
    generate_puml_and_xmi(output_file)
    
    end_time = time.time()
    metrics["total_duration"] = end_time - start_time
    save_metrics(metrics, output_file)
    
    return final_AD

def main():
    parser = argparse.ArgumentParser(description="Run model processing on dataset files.")
    parser.add_argument("--model", default="gpt41mini", help="Model name to use")
    parser.add_argument("--dataset", default="Test", help="Dataset folder")
    parser.add_argument("--output", default="Test", help="Output directory")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    set_model(args.model)
    print(f"Using Model:\t{args.model}")

    model_output_folder = os.path.join(args.output, args.model)
    os.makedirs(model_output_folder, exist_ok=True)

    for root, dirs, files in os.walk(args.dataset):
        for file in files:
            if file.endswith(".txt"):
                file_path = os.path.join(root, file)
                output_file_name = os.path.splitext(file)[0] + ".txt"
                output_file_path = os.path.join(model_output_folder, output_file_name)

                if os.path.exists(output_file_path):
                    print(f"Skipping {file} (already exists in output).")
                    continue

                final_AD = process_description(
                    file_path=file_path,
                    output_folder=args.output,
                    model_output_folder=model_output_folder,
                    dataset=args.dataset,
                    verbose=args.verbose
                )

if __name__ == "__main__":
    main()
