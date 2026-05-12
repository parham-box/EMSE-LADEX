import csv
import sys
import os
from collections import defaultdict
import xml.etree.ElementTree as ET
from xml.dom import minidom

def parse_csv_graph(csv_text):
    lines = [line for line in csv_text.strip().split('\n') if line.strip() and not line.startswith('#')]
    reader = csv.DictReader(lines)
    
    nodes = {}
    edges = []
    
    # 1. Safely Parse Nodes and Edges (Prevents overwriting duplicate IDs)
    for row in reader:
        nid = row['id']
        if nid not in nodes:
            nodes[nid] = row
            
        parents = [p.strip() for p in row.get('parent', '').split(',') if p.strip()]
        label = row.get('transition_label', '').strip().strip('"')
        
        for p in parents:
            if p:
                edges.append({'source': p, 'target': nid, 'label': label})
                
    return nodes, edges

def csv_to_plantuml_final(csv_text):
    nodes, edges = parse_csv_graph(csv_text)
    
    children_of = defaultdict(list)
    parents_of = defaultdict(list)
    edge_labels = {}
    
    for edge in edges:
        src = edge['source']
        tgt = edge['target']
        children_of[src].append(tgt)
        parents_of[tgt].append(src)
        if edge['label']:
            edge_labels[(src, tgt)] = edge['label']

    def edge_label(src, tgt):
        return edge_labels.get((src, tgt), '')

    output = ["@startuml", "!theme plain", "start"]
    visited = set()

    def get_merge_node(start_node_id):
        children = children_of.get(start_node_id, [])
        if len(children) < 2: return None
        
        reachable_sets = []
        for child in children:
            r = set()
            q = [child]
            while q:
                c = q.pop(0)
                if c not in r:
                    r.add(c)
                    for cc in children_of.get(c, []):
                        if cc not in r: q.append(cc)
            reachable_sets.append(r)
            
        intersection = reachable_sets[0]
        for r in reachable_sets[1:]:
            intersection = intersection.intersection(r)
            
        if not intersection: return None
        
        q = list(children)
        v = set(children)
        while q:
            c = q.pop(0)
            if c in intersection:
                return c
            for cc in children_of.get(c, []):
                if cc not in v:
                    v.add(cc)
                    q.append(cc)
        return None

    def process_node(node_id, stop_node=None, incoming_label=None):
        if node_id == stop_node or node_id in visited:
            return
        
        visited.add(node_id)
        node = nodes[node_id]
        name = node['name'].strip('"')
        raw_type = node['type'].lower()
        
        # Normalize vocabulary
        if raw_type in ('start', 'init'): ntype = 'init'
        elif raw_type in ('condition', 'decision'): ntype = 'decision'
        elif raw_type in ('end',): ntype = 'end'
        elif raw_type in ('fork',): ntype = 'fork'
        elif raw_type in ('merge', 'join'): ntype = 'merge'
        else: ntype = 'action'

        children = children_of.get(node_id, [])

        if incoming_label and ntype not in ("merge", "join", "init"):
            output.append(f"-> {incoming_label};")

        if ntype == "init":
            if children:
                child_id = children[0]
                lbl = edge_label(node_id, child_id)
                if child_id == stop_node:
                    if lbl: output.append(f"-> {lbl};")
                else:
                    process_node(child_id, stop_node=stop_node, incoming_label=lbl)

        elif ntype == "decision":
            merge_node = get_merge_node(node_id)
            branch_stop = merge_node if merge_node is not None else stop_node
            
            cond_name = name if name else ""

            if len(children) > 2:
                output.append(f"switch ({cond_name}?)")
                for i, child in enumerate(children):
                    lbl = edge_label(node_id, child).strip()
                    if not lbl:
                        lbl = "else" if i == len(children) - 1 else f"case {i+1}"
                    output.append(f"case ({lbl})")
                    
                    if child != branch_stop and child not in visited:
                        process_node(child, stop_node=branch_stop)
                output.append("endswitch")
                
            elif len(children) > 0:
                first_child = children[0]
                output.append(f"if ({cond_name}?) then ({edge_label(node_id, first_child) or ' '})")
                
                if first_child != branch_stop and first_child not in visited:
                    process_node(first_child, stop_node=branch_stop)
                
                if len(children) > 1:
                    child2 = children[1]
                    output.append(f"else ({edge_label(node_id, child2) or ' '})")
                    if child2 != branch_stop and child2 not in visited:
                        process_node(child2, stop_node=branch_stop)
                
                output.append("endif")
            
            if merge_node:
                process_node(merge_node, stop_node=stop_node)

        elif ntype == "end":
            if name:
                output.append(f":{name};")
            output.append("stop")

        elif ntype == "fork":
            join_node = get_merge_node(node_id)
            if len(children) > 1:
                output.append("split")
                for i, child_id in enumerate(children):
                    lbl = edge_label(node_id, child_id)
                    if child_id == join_node:
                        if lbl: output.append(f"-> {lbl};")
                    else:
                        process_node(child_id, stop_node=join_node, incoming_label=lbl)
                    if i < len(children) - 1:
                        output.append("split again")
                output.append("end split")
            elif len(children) == 1:
                child_id = children[0]
                lbl = edge_label(node_id, child_id)
                if child_id == join_node:
                    if lbl: output.append(f"-> {lbl};")
                else:
                    process_node(child_id, stop_node=join_node, incoming_label=lbl)
                
            if join_node:
                process_node(join_node, stop_node=stop_node)

        elif ntype in ("merge", "join"):
            if children:
                child_id = children[0]
                lbl = edge_label(node_id, child_id)
                if child_id == stop_node:
                    if lbl: output.append(f"-> {lbl};")
                else:
                    process_node(child_id, stop_node=stop_node, incoming_label=lbl)

        else:
            node_text = name if name else " "
            output.append(f":{node_text};")
            
            if not children:
                if ntype != 'end':
                    output.append("stop")
            elif len(children) > 1:
                merge_node = get_merge_node(node_id)
                output.append("split")
                for i, child_id in enumerate(children):
                    lbl = edge_label(node_id, child_id)
                    if child_id == merge_node:
                        if lbl: output.append(f"-> {lbl};")
                    else:
                        process_node(child_id, stop_node=merge_node, incoming_label=lbl)
                    if i < len(children) - 1:
                        output.append("split again")
                output.append("end split")
                
                if merge_node:
                    process_node(merge_node, stop_node=stop_node)
            else:
                child_id = children[0]
                lbl = edge_label(node_id, child_id)
                if child_id == stop_node:
                    if lbl: output.append(f"-> {lbl};")
                else:
                    process_node(child_id, stop_node=stop_node, incoming_label=lbl)

    start_node = next((id for id, n in nodes.items() if n['type'].lower() in ('start', 'init')), None)
    if start_node:
        process_node(start_node)

    output.append("@enduml")
    return "\n".join(output)

def csv_to_uml_xmi(csv_text):
    nodes, edges = parse_csv_graph(csv_text)
    
    children_of = defaultdict(list)
    for edge in edges:
        children_of[edge['source']].append(edge['target'])
            
    XMI_NS = "http://www.omg.org/spec/XMI/20131001"
    UML_NS = "http://www.eclipse.org/uml2/5.0.0/UML"
    
    ET.register_namespace('xmi', XMI_NS)
    ET.register_namespace('uml', UML_NS)
    
    XMI_TYPE = f"{{{XMI_NS}}}type"
    XMI_ID = f"{{{XMI_NS}}}id"

    root = ET.Element(f"{{{UML_NS}}}Model", {
        XMI_ID: '_model_1',
        'name': 'LADEX_Model'
    })
    
    ACTIVITY_ID = '_Activity_1'
    
    activity = ET.SubElement(root, 'packagedElement', {
        XMI_TYPE: 'uml:Activity',
        XMI_ID: ACTIVITY_ID,
        'name': 'CsvActivity'
    })
    
    for node_id, node in nodes.items():
        raw_type = node['type'].lower()
        name = node['name'].strip('"')
        xmi_id = f"_node_{node_id}"
        
        if raw_type in ('start', 'init'): uml_class = 'InitialNode'
        elif raw_type == 'end': uml_class = 'ActivityFinalNode'
        elif raw_type in ('condition', 'decision'): uml_class = 'DecisionNode' 
        elif raw_type in ('merge',): uml_class = 'MergeNode'
        elif raw_type in ('fork',): uml_class = 'ForkNode'
        elif raw_type in ('join',): uml_class = 'JoinNode'
        else: uml_class = 'OpaqueAction'
                 
        ET.SubElement(activity, 'node', {
            XMI_TYPE: f'uml:{uml_class}',
            XMI_ID: xmi_id,
            'name': name,
            'activity': ACTIVITY_ID 
        })
        
    for src_id, node in nodes.items():
        if not children_of[src_id] and node['type'].lower() != 'end':
            final_node_id = f"_flow_final_{src_id}"
            ET.SubElement(activity, 'node', {
                XMI_TYPE: 'uml:FlowFinalNode',
                XMI_ID: final_node_id,
                'name': 'FlowEnd',
                'activity': ACTIVITY_ID
            })
            ET.SubElement(activity, 'edge', {
                XMI_TYPE: 'uml:ControlFlow',
                XMI_ID: f"_edge_terminate_{src_id}",
                'source': f"_node_{src_id}",
                'target': final_node_id,
                'activity': ACTIVITY_ID
            })
            
    for edge in edges:
        src_id = edge['source']
        tgt_id = edge['target']
        edge_label = edge['label']
        
        edge_xmi_id = f"_edge_{src_id}_{tgt_id}"
        
        edge_attrs = {
            XMI_TYPE: 'uml:ControlFlow',
            XMI_ID: edge_xmi_id,
            'source': f"_node_{src_id}",
            'target': f"_node_{tgt_id}",
            'activity': ACTIVITY_ID 
        }
        
        if edge_label:
            edge_attrs['name'] = edge_label
            
        ET.SubElement(activity, 'edge', edge_attrs)
            
    xml_str = ET.tostring(root, encoding='utf-8', xml_declaration=True)
    return minidom.parseString(xml_str).toprettyxml(indent="  ")

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 csvToPlant.py <input.csv>")
        sys.exit(1)

    csv_path = sys.argv[1]
    if not os.path.isfile(csv_path):
        print(f"CSV file not found: {csv_path}")
        sys.exit(1)

    with open(csv_path, 'r', encoding='utf-8') as f:
        csv_text = f.read()

    plantuml_str = csv_to_plantuml_final(csv_text)
    puml_path = os.path.splitext(csv_path)[0] + ".puml"
    with open(puml_path, 'w', encoding='utf-8') as f:
        f.write(plantuml_str)
    print(f"PlantUML file written to: {puml_path}")

    xmi_str = csv_to_uml_xmi(csv_text)
    xmi_path = os.path.splitext(csv_path)[0] + ".xmi"
    with open(xmi_path, 'w', encoding='utf-8') as f:
        f.write(xmi_str)
    print(f"UML XMI file written to: {xmi_path}")

if __name__ == "__main__":
    main()