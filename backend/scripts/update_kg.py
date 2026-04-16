import json
from pathlib import Path

path = Path('backend/data/domain_kg.json')

data = json.loads(path.read_text(encoding='utf-8-sig'))

nodes = {n['id']: n for n in data.get('nodes', [])}

def upsert(node):
    nodes[node['id']] = node

upsert({
    'id': 'sepsis',
    'label': 'Sepsis',
    'type': 'condition',
    'ontology_code': 'SNOMED:91302008',
    'description': 'Life-threatening organ dysfunction caused by dysregulated host response to infection.'
})
upsert({
    'id': 'septic_shock',
    'label': 'Septic shock',
    'type': 'condition',
    'ontology_code': 'SNOMED:76571007',
    'description': 'Subset of sepsis with circulatory and cellular metabolism abnormalities and hypotension.'
})
upsert({
    'id': 'sirs',
    'label': 'Systemic inflammatory response syndrome',
    'type': 'condition',
    'ontology_code': 'SNOMED:238149007',
    'description': 'Systemic inflammatory response defined by abnormal temperature, heart rate, respiratory rate, or WBC.'
})
upsert({
    'id': 'bacteremia',
    'label': 'Bacteremia',
    'type': 'condition',
    'ontology_code': 'SNOMED:5758002',
    'description': 'Presence of bacteria in the bloodstream.'
})
upsert({
    'id': 'aki',
    'label': 'Acute kidney injury',
    'type': 'organ_system',
    'ontology_code': 'SNOMED:14669001',
    'description': 'Acute reduction in kidney function.'
})
upsert({
    'id': 'ards',
    'label': 'Acute respiratory distress syndrome',
    'type': 'organ_system',
    'ontology_code': 'SNOMED:67782005',
    'description': 'Severe inflammatory lung injury with hypoxemia.'
})
upsert({
    'id': 'dic',
    'label': 'Disseminated intravascular coagulation',
    'type': 'organ_system',
    'ontology_code': 'SNOMED:67406007',
    'description': 'Systemic activation of coagulation with microvascular thrombosis.'
})
upsert({
    'id': 'sepsis_encephalopathy',
    'label': 'Sepsis-associated encephalopathy',
    'type': 'condition',
    'ontology_code': 'SNOMED:1204463009',
    'description': 'Acute brain dysfunction associated with sepsis.'
})

upsert({
    'id': 'lactate',
    'label': 'Serum lactate',
    'type': 'lab',
    'ontology_code': 'LOINC:2524-7',
    'description': 'Lactate [Moles/volume] in Serum or Plasma.'
})
upsert({
    'id': 'procalcitonin',
    'label': 'Procalcitonin',
    'type': 'lab',
    'ontology_code': 'LOINC:33959-8',
    'description': 'Procalcitonin [Mass/volume] in Serum or Plasma.'
})
upsert({
    'id': 'crp',
    'label': 'C-reactive protein',
    'type': 'lab',
    'ontology_code': 'LOINC:1988-5',
    'description': 'C reactive protein [Mass/volume] in Serum or Plasma.'
})
upsert({
    'id': 'wbc',
    'label': 'White blood cell count',
    'type': 'lab',
    'ontology_code': 'LOINC:6690-2',
    'description': 'Leukocytes [#/volume] in Blood by Automated count.'
})
upsert({
    'id': 'platelet_count',
    'label': 'Platelet count',
    'type': 'lab',
    'ontology_code': 'LOINC:777-3',
    'description': 'Platelets [#/volume] in Blood by Automated count.'
})
upsert({
    'id': 'creatinine',
    'label': 'Serum creatinine',
    'type': 'lab',
    'ontology_code': 'LOINC:2160-0',
    'description': 'Creatinine [Mass/volume] in Serum or Plasma.'
})
upsert({
    'id': 'bilirubin',
    'label': 'Total bilirubin',
    'type': 'lab',
    'ontology_code': 'LOINC:1975-2',
    'description': 'Bilirubin.total [Mass/volume] in Serum or Plasma.'
})
upsert({
    'id': 'blood_culture',
    'label': 'Blood culture',
    'type': 'diagnostic',
    'ontology_code': 'LOINC:600-7',
    'description': 'Bacteria identified in Blood by Culture.'
})

upsert({
    'id': 'a41_9',
    'label': 'A41.9 Sepsis, unspecified organism',
    'type': 'icd_code',
    'ontology_code': 'ICD10:A41.9',
    'description': 'ICD-10-CM code for sepsis, unspecified organism.'
})

node_list = list(nodes.values())

edges = data.get('edges', [])
edge_set = {(e['source'], e['target'], e['relation']) for e in edges}

def add_edge(source, target, relation):
    key = (source, target, relation)
    if key not in edge_set:
        edges.append({'source': source, 'target': target, 'relation': relation})
        edge_set.add(key)

add_edge('sepsis', 'a41_9', 'coded_as')
add_edge('sepsis', 'septic_shock', 'progresses_to')
add_edge('sepsis', 'sirs', 'associated_with')
add_edge('sepsis', 'bacteremia', 'associated_with')
add_edge('sepsis', 'blood_culture', 'diagnosed_by')
add_edge('sepsis', 'lactate', 'measured_by')
add_edge('sepsis', 'procalcitonin', 'measured_by')
add_edge('sepsis', 'crp', 'measured_by')
add_edge('sepsis', 'wbc', 'measured_by')
add_edge('sepsis', 'platelet_count', 'measured_by')
add_edge('sepsis', 'creatinine', 'measured_by')
add_edge('sepsis', 'bilirubin', 'measured_by')
add_edge('sepsis', 'aki', 'complication_of')
add_edge('sepsis', 'ards', 'complication_of')
add_edge('sepsis', 'dic', 'complication_of')
add_edge('sepsis', 'sepsis_encephalopathy', 'complication_of')

out = {'nodes': node_list, 'edges': edges}
path.write_text(json.dumps(out, indent=2), encoding='utf-8')
