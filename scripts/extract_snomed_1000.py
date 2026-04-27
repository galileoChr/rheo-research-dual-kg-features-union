import csv
import os

csv.field_size_limit(10_000_000)

BASE = "SNOMED-CT/SnomedCT_InternationalRF2_PRODUCTION_20260401T120000Z/Snapshot/Terminology"
CONCEPTS_FILE = f"{BASE}/sct2_Concept_Snapshot_INT_20260401.txt"
DESCRIPTIONS_FILE = f"{BASE}/sct2_Description_Snapshot-en_INT_20260401.txt"
OUTPUT_SQL = "scripts/snomed_seed_1000.sql"
OUTPUT_CSV = "scripts/snomed_1000.csv"

FSN_TYPE = "900000000000003001"

# Load FSNs for all concepts (active descriptions only)
print("Loading descriptions...")
fsn = {}
with open(DESCRIPTIONS_FILE, encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        if row["active"] == "1" and row["typeId"] == FSN_TYPE:
            fsn[row["conceptId"]] = row["term"]

# Load first 1000 active concepts
print("Loading concepts...")
concepts = []
with open(CONCEPTS_FILE, encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        if row["active"] == "1":
            concept_id = row["id"]
            term = fsn.get(concept_id, "")
            concepts.append({
                "id": concept_id,
                "effective_time": row["effectiveTime"],
                "module_id": row["moduleId"],
                "definition_status_id": row["definitionStatusId"],
                "fsn": term,
            })
        if len(concepts) == 1000:
            break

# Write CSV
with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "effective_time", "module_id", "definition_status_id", "fsn"])
    writer.writeheader()
    writer.writerows(concepts)

# Write SQL migration
with open(OUTPUT_SQL, "w", encoding="utf-8") as f:
    f.write("""-- SNOMED CT concepts seed (1000 active concepts, April 2026 release)
CREATE TABLE IF NOT EXISTS snomed_concepts (
    id BIGINT PRIMARY KEY,
    effective_time DATE,
    module_id BIGINT,
    definition_status_id BIGINT,
    fsn TEXT
);

INSERT INTO snomed_concepts (id, effective_time, module_id, definition_status_id, fsn) VALUES\n""")

    rows = []
    for c in concepts:
        fsn_escaped = c["fsn"].replace("'", "''")
        eff = f"{c['effective_time'][:4]}-{c['effective_time'][4:6]}-{c['effective_time'][6:]}"
        rows.append(
            f"  ({c['id']}, '{eff}', {c['module_id']}, {c['definition_status_id']}, '{fsn_escaped}')"
        )
    f.write(",\n".join(rows))
    f.write("\nON CONFLICT (id) DO NOTHING;\n")

print(f"Done. {len(concepts)} concepts written to {OUTPUT_CSV} and {OUTPUT_SQL}")
