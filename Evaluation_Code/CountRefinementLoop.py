import json
import glob
import os

files = glob.glob('./Results/**/*_metrics.json', recursive=True)
files = [f for f in files if 'baseline' not in f.lower()]
total_improve_calls = 0
total_procedures = 0
files_with_more_than_5_calls = 0
files_between_5_and_10_calls = 0

for f in files:
    try:
        with open(f, 'r') as file_obj:
            data = json.load(file_obj)
            file_improve_calls = 0
            for proc in data.get('processed_procedures', []):
                total_procedures += 1
                calls_in_proc = len(proc.get('improve_calls', []))
                total_improve_calls += calls_in_proc
                file_improve_calls += calls_in_proc
            
            if file_improve_calls > 5:
                files_with_more_than_5_calls += 1
            if 5 <= file_improve_calls <= 10:
                files_between_5_and_10_calls += 1
    except Exception as e:
        print(f'Error reading {f}: {e}')

if total_procedures > 0:
    print(f'Total refinement loops called: {total_improve_calls}')
    print(f'Total procedures with a refinement loop: {total_procedures}')
    print(f'Average refinement loops per procedure: {total_improve_calls / total_procedures}')
    print(f'Files with more than 5 refinement loops: {files_with_more_than_5_calls}')
    print(f'Files with between 5 and 10 refinement loops (inclusive): {files_between_5_and_10_calls}')
    print(f'Files with more than 10 refinement loops: {files_with_more_than_5_calls - files_between_5_and_10_calls}')
