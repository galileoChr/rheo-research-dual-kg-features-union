"""
Experiment 2: Chain Quality Evaluation

Evaluates reasoning chains produced by the pipeline on three axes:
  1. Gemini factual accuracy + clinical coherence per chain
  2. SNOMED ontological distance between chain endpoints
  3. Constraint pass rate per chain

Usage (evaluate existing chains):
    python evaluate_chains.py

Usage (acquire a larger document, run full pipeline, then evaluate):
    python evaluate_chains.py --acquire [--env PATH]

The --acquire flag tries NICE guidelines first, falls back to an expanded
25-section synthetic pneumonia guideline if the network is unavailable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gm_vae_utils import log_json, write_json
from reasoning_constraints import validate_chain

DATA_DIR    = SCRIPT_DIR / "data"
RESULTS_DIR = SCRIPT_DIR / "results"
MODEL       = "gemini-2.5-flash"

CHAIN_EVAL_PROMPT = """\
You are a clinical knowledge evaluator.

Below is a reasoning chain extracted from a clinical guideline. Each step is a
relationship between two medical concepts.

Chain:
{chain_formatted}

Source evidence:
{evidence_texts}

Evaluate this chain on three criteria. Answer ONLY with a valid JSON object — no preamble.

1. factual_accuracy: Does each step accurately reflect the source evidence?
   (list of true/false, one per step)
2. clinical_coherence: Does the chain represent a valid clinical reasoning path?
   (true or false for the whole chain)
3. coherence_explanation: One sentence explaining the coherence verdict.
4. missing_steps: Obvious intermediate concepts missing from the chain, or [].

{{
  "factual_accuracy": [true, true],
  "clinical_coherence": true,
  "coherence_explanation": "...",
  "missing_steps": []
}}\
"""

EXPANDED_SYNTHETIC = """\
[SYNTHETIC DOCUMENT — EXPANDED]
Title: Community-Acquired Pneumonia: Extended Clinical Guideline

== Section 1: Definition ==
Community-acquired pneumonia (CAP) is an acute infection of the lung parenchyma acquired outside hospital or healthcare settings. It is characterised by symptoms of acute lower respiratory tract infection (cough, fever, pleuritic chest pain) and new radiographic shadowing.

== Section 2: Etiology ==
The most common causative agent of CAP is Streptococcus pneumoniae. Other causative organisms include Haemophilus influenzae, Mycoplasma pneumoniae, Legionella pneumophila, and SARS-CoV-2. In immunocompromised patients, Pneumocystis jirovecii and Aspergillus fumigatus may cause opportunistic pneumonia. Viral pneumonia caused by influenza A may be complicated by secondary bacterial pneumonia.

== Section 3: Risk Factors ==
Risk factors for CAP include advanced age, smoking, alcohol misuse, chronic obstructive pulmonary disease (COPD), diabetes mellitus, chronic heart failure, immunosuppression, and malnutrition. HIV infection is a major risk factor for recurrent pneumonia and Pneumocystis pneumonia. Aspiration is a risk factor for aspiration pneumonia, particularly in patients with dysphagia or reduced consciousness.

== Section 4: Clinical Presentation ==
Patients with CAP typically present with fever, productive cough, dyspnoea, and pleuritic chest pain. Physical examination may reveal decreased breath sounds, dullness to percussion, and bronchial breathing over consolidated lung. Haemoptysis may occur in severe cases. Elderly patients may present atypically with confusion, falls, or decompensation of underlying comorbidities without prominent respiratory symptoms.

== Section 5: Diagnosis ==
Chest X-ray confirms the diagnosis of pneumonia by demonstrating consolidation, interstitial shadowing, or pleural effusion. Blood cultures should be taken before antibiotics in hospitalised patients. Sputum cultures identify the causative organism in approximately 30% of cases. Urinary antigen tests for Streptococcus pneumoniae and Legionella pneumophila have high specificity. CURB-65 score assesses severity: confusion, urea >7 mmol/L, respiratory rate ≥30/min, blood pressure <90/60 mmHg, and age ≥65 years.

== Section 6: Severity Assessment ==
CURB-65 score 0-1 indicates low severity (managed in community), score 2 indicates moderate severity (hospital assessment), and score 3-5 indicates high severity (requires hospital admission and urgent treatment). Oxygen saturation below 94% on room air indicates the need for supplemental oxygen. Bilateral opacity on chest X-ray is associated with increased mortality.

== Section 7: Empirical Antibiotic Therapy ==
Low-severity CAP is treated with oral amoxicillin as first-line empirical therapy. Patients allergic to penicillin should receive a macrolide such as clarithromycin or doxycycline. Moderate-severity CAP requires intravenous co-amoxiclav plus a macrolide to cover atypical organisms. High-severity CAP is treated with intravenous co-amoxiclav and clarithromycin, or a fluoroquinolone such as levofloxacin if Legionella is suspected. Duration of treatment is typically 5 days for low-severity, 7 days for moderate, and 10 days for severe CAP.

== Section 8: Pathogen-Directed Therapy ==
When Streptococcus pneumoniae is identified by blood culture or urinary antigen, amoxicillin is the antibiotic of choice. Atypical pneumonia due to Mycoplasma pneumoniae or Chlamydophila pneumoniae is treated with a macrolide or doxycycline, as these organisms have no cell wall and are intrinsically resistant to beta-lactam antibiotics. Legionella pneumophila pneumonia is treated with a fluoroquinolone or macrolide, with rifampicin added in severe cases. Pneumocystis jirovecii pneumonia is treated with high-dose co-trimoxazole.

== Section 9: Treatment Failure ==
Failure to improve after 48-72 hours of antibiotic therapy should prompt reassessment. Possible causes include resistant organism, incorrect diagnosis, parapneumonic effusion, empyema, or lung abscess. CT thorax should be performed when chest X-ray is non-diagnostic. Bronchoscopy with bronchoalveolar lavage may identify unusual pathogens. Treatment failure is associated with Legionella infection, MRSA pneumonia, and underlying malignancy.

== Section 10: Supportive Care ==
Supplemental oxygen should be administered to maintain oxygen saturation 94-98% in most patients or 88-92% in patients with COPD and risk of hypercapnic respiratory failure. Fluid resuscitation with intravenous crystalloids is indicated for dehydration and septic shock. Analgesics including paracetamol and NSAIDs provide symptomatic relief for pleuritic chest pain. Physiotherapy assists sputum clearance in patients with productive cough and bronchiectasis.

== Section 11: Complications ==
Pleural effusion complicates 40% of hospitalised CAP cases. Parapneumonic effusion requires diagnostic thoracocentesis to exclude empyema. Empyema thoracis is treated with intercostal chest drain insertion and intrapleural fibrinolysis or surgical decortication. Lung abscess is caused by aspiration of oral flora including anaerobes such as Bacteroides and Fusobacterium. Sepsis and septic shock complicate severe CAP and require urgent resuscitation following Sepsis-6 protocol. Acute hypercapnic respiratory failure may develop in patients with underlying COPD.

== Section 12: Respiratory Support ==
Non-invasive ventilation (NIV) with bilevel positive airway pressure (BiPAP) is indicated for acute hypercapnic respiratory failure in COPD patients who fail to improve with controlled oxygen therapy. High-flow nasal oxygen (HFNO) is used for hypoxaemic respiratory failure without hypercapnia. Invasive mechanical ventilation is required for respiratory arrest, inability to maintain airway, or failure of NIV. Prone positioning reduces mortality in invasive ventilation for severe pneumonia with ARDS.

== Section 13: Prevention ==
Pneumococcal polysaccharide vaccine (PPV23) is recommended for all adults aged 65 years and over and for patients with chronic disease. Pneumococcal conjugate vaccine (PCV13) provides broader coverage and is offered to immunocompromised patients. Annual influenza vaccination reduces the incidence of influenza A pneumonia. Smoking cessation reduces the risk of recurrent pneumonia. COVID-19 vaccination reduces the severity of SARS-CoV-2 pneumonia.

== Section 14: Hospital vs Community Management ==
Patients with CURB-65 score 0-1 can be managed in the community with oral antibiotics. CURB-65 score 2 requires hospital assessment; admission should be considered based on social circumstances. CURB-65 score 3 or more indicates high mortality risk and requires hospital admission. Patients requiring supplemental oxygen, intravenous antibiotics, or intravenous fluids require inpatient care. ICU admission criteria include septic shock refractory to initial resuscitation and respiratory failure requiring mechanical ventilation.

== Section 15: Differential Diagnosis ==
The differential diagnosis of CAP includes pulmonary embolism, heart failure, lung cancer, pulmonary tuberculosis, and cryptogenic organising pneumonia. Pulmonary embolism may present with haemoptysis, pleuritic pain, and hypoxaemia without consolidation on chest X-ray. Heart failure causes bilateral lower lobe shadowing with upper lobe venous diversion and pleural effusions. Pulmonary tuberculosis should be considered in patients from high-incidence countries, HIV-positive patients, and those who fail to respond to standard antibiotic therapy. CT pulmonary angiography distinguishes pulmonary embolism from pneumonia when clinical uncertainty persists.

== Section 16: Microbiological Diagnosis ==
Blood cultures should be incubated for 5 days before reporting as negative. Legionella urinary antigen detects serogroup 1, which causes 80% of Legionella CAP. Pneumococcal urinary antigen has 70% sensitivity and >95% specificity. Paired serological testing for Mycoplasma, Chlamydophila, and Legionella confirms atypical infection retrospectively. Nasopharyngeal swabs for respiratory virus multiplex PCR identify viral coinfection in 30% of CAP admissions. Bronchoscopy with protected specimen brush quantitative culture is the gold standard for ventilator-associated pneumonia.

== Section 17: Radiological Features ==
Lobar consolidation suggests pneumococcal pneumonia or Klebsiella pneumoniae. Interstitial pattern suggests atypical pneumonia due to Mycoplasma or viral infection. Bilateral lower lobe consolidation is typical of aspiration pneumonia. Cavitation within consolidation suggests Staphylococcus aureus, Klebsiella, or anaerobic infection. Pleural effusion may obscure the base of the lung and requires decubitus film or ultrasound to characterise. CT thorax with contrast delineates mediastinal lymphadenopathy and distinguishes malignancy from infection.

== Section 18: Special Populations — Elderly ==
Elderly patients with pneumonia are at higher risk of dehydration, confusion, falls, and functional decline. Atypical presentation without fever or productive cough is common in patients over 80 years. Aspiration risk is increased by dysphagia, dementia, and Parkinson disease. Functional status at presentation (modified Rankin scale, Barthel index) predicts 30-day mortality independently of CURB-65. Early involvement of geriatric medicine and physiotherapy improves outcomes.

== Section 19: Special Populations — Immunocompromised ==
Immunocompromised patients are at risk of opportunistic infections including Pneumocystis pneumonia, invasive aspergillosis, cytomegalovirus pneumonitis, and disseminated fungal infection. Patients on high-dose corticosteroids for more than 4 weeks require Pneumocystis prophylaxis with co-trimoxazole. Solid organ transplant recipients are susceptible to bacterial pneumonia, viral reactivation, and fungal infection in the first year post-transplant. Bone marrow transplant recipients with neutropenia are at high risk of invasive aspergillosis requiring empirical antifungal therapy.

== Section 20: Aspiration Pneumonia ==
Aspiration pneumonia results from inhalation of oropharyngeal contents into the lower respiratory tract. Common organisms include Streptococcus milleri, oral anaerobes, and Gram-negative enteric bacteria. Risk factors include dysphagia secondary to stroke, neurodegenerative disease, or head and neck cancer, as well as reduced consciousness from sedation or alcohol. Treatment with co-amoxiclav covers oral flora and Gram-negative organisms. Metronidazole should be added for confirmed anaerobic infection or lung abscess.

== Section 21: Follow-up and Imaging ==
Follow-up chest X-ray should be performed at 6 weeks in patients over 50 years or those with persistent symptoms to exclude underlying malignancy. Resolution of consolidation is slower in elderly patients and those with severe pneumonia. Patients who smoke should be strongly advised to stop. Spirometry at follow-up identifies previously undiagnosed COPD in patients who present with pneumonia. CT chest is indicated if the 6-week X-ray remains abnormal.

== Section 22: Healthcare-Associated Pneumonia ==
Healthcare-associated pneumonia (HCAP) occurs in patients hospitalised for 2 days in the preceding 90 days, residents of nursing homes, recipients of home intravenous therapy, and patients receiving chronic haemodialysis. HCAP is associated with multidrug-resistant organisms including MRSA, Pseudomonas aeruginosa, Acinetobacter, and extended-spectrum beta-lactamase-producing Enterobacteriaceae. Empirical treatment requires broad-spectrum agents including piperacillin-tazobactam or a carbapenem, combined with vancomycin if MRSA is suspected.

== Section 23: Severity Scoring and Prognostication ==
PSI (Pneumonia Severity Index) classifies patients into five risk classes based on demographic, comorbidity, clinical, and laboratory variables. Class I-II patients have <1% mortality and can be managed at home. Class III has 2.8% mortality; class IV 8.2%; class V 29.2%. CURB-65 is simpler and widely used in UK practice; it performs similarly to PSI for mortality prediction. Procalcitonin above 0.25 ng/mL suggests bacterial infection and supports initiation of antibiotics. CRP above 100 mg/L indicates significant inflammatory response to infection.

== Section 24: Discharge Criteria ==
Patients are suitable for hospital discharge when they are clinically stable: temperature <37.8°C, heart rate <100/min, respiratory rate <24/min, systolic BP >90 mmHg, oxygen saturation ≥93% on room air, and tolerating oral intake. Early supported discharge with community follow-up reduces hospital length of stay without increasing readmission. Patients with residual pleural effusion, persistent hypoxia, or inability to self-care require continued inpatient management. Discharge summary should include the causative organism, antibiotic prescribed, duration of treatment, and plan for follow-up imaging.

== Section 25: Monitoring and Response Assessment ==
Response to antibiotic therapy is assessed at 48-72 hours. Markers of improvement include defervescence, improved oxygenation, reduced inflammatory markers (CRP, WBC), and improved chest X-ray. Failure to improve should prompt microbiological review, imaging review, and consideration of an alternative diagnosis. Sequential lactate measurement guides resuscitation in septic patients. Oxygen saturation should be monitored continuously in patients requiring supplemental oxygen.
"""


# ── Gemini helpers ─────────────────────────────────────────────────────────────

def setup_gemini(env_path: str):
    if not os.environ.get("GEMINI_API_KEY"):
        env_file = Path(env_path)
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("GEMINI_API_KEY="):
                    os.environ["GEMINI_API_KEY"] = line.split("=", 1)[1].strip()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None
    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except ImportError:
        return None


def call_gemini(client, prompt: str, retries: int = 2) -> str:
    for attempt in range(retries + 1):
        try:
            time.sleep(1)
            resp = client.models.generate_content(model=MODEL, contents=prompt)
            return (resp.text or "").strip()
        except Exception as exc:
            if attempt == retries:
                log_json("WARN", "evaluate_chains", "gemini_error", str(exc))
                return ""
            time.sleep(2 ** attempt)
    return ""


def parse_json_from_llm(text: str) -> dict | None:
    # Strip markdown fences
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"\s*```$", "", text, flags=re.MULTILINE)
    # Find first JSON object
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


# ── SNOMED distance ────────────────────────────────────────────────────────────

def snomed_distance(G, source_sctid: str | None, target_sctid: str | None) -> float:
    if not source_sctid or not target_sctid or source_sctid == target_sctid:
        return float("inf")
    try:
        import networkx as nx
        return nx.shortest_path_length(G, source_sctid, target_sctid)
    except Exception:
        return float("inf")


# ── Chain evaluation ───────────────────────────────────────────────────────────

def format_chain(chain: dict) -> str:
    lines = []
    for edge in chain.get("edges", []):
        lines.append(
            f"  {edge.get('source_term', '?')} --{edge.get('rel_type', '?')}--> "
            f"{edge.get('target_term', '?')}  [{edge.get('source_tag', '?')} → {edge.get('target_tag', '?')}]"
        )
    return "\n".join(lines) or "  (empty chain)"


def format_evidence(chain: dict) -> str:
    seen: set[str] = set()
    parts: list[str] = []
    for edge in chain.get("edges", []):
        ev = edge.get("evidence", "")
        pid = edge.get("passage_id", "")
        if ev and ev not in seen:
            parts.append(f"[{pid}] {ev[:200]}")
            seen.add(ev)
    return "\n".join(parts) or "(no evidence)"


def evaluate_chain_gemini(chain: dict, client) -> dict:
    prompt = CHAIN_EVAL_PROMPT.format(
        chain_formatted=format_chain(chain),
        evidence_texts=format_evidence(chain),
    )
    raw = call_gemini(client, prompt)
    parsed = parse_json_from_llm(raw)
    if parsed is None:
        n_edges = len(chain.get("edges", []))
        return {
            "factual_accuracy": [None] * n_edges,
            "factual_accuracy_rate": None,
            "clinical_coherence": None,
            "coherence_explanation": "LLM parse failed",
            "missing_steps": [],
            "llm_raw": raw[:200],
        }
    fa = parsed.get("factual_accuracy", [])
    fa_rate = sum(1 for x in fa if x is True) / max(1, len(fa)) if fa else None
    return {
        "factual_accuracy": fa,
        "factual_accuracy_rate": round(fa_rate, 4) if fa_rate is not None else None,
        "clinical_coherence": parsed.get("clinical_coherence"),
        "coherence_explanation": parsed.get("coherence_explanation", ""),
        "missing_steps": parsed.get("missing_steps", []),
    }


def quality_score(eval_result: dict, dist: float, constraint_passed: bool) -> float:
    fa = eval_result.get("factual_accuracy_rate") or 0.0
    coh = 1.0 if eval_result.get("clinical_coherence") is True else 0.0
    snomed_ok = 1.0 if dist <= 3 else (0.5 if dist <= 5 else 0.0)
    con = 1.0 if constraint_passed else 0.0
    return round(fa * 0.4 + coh * 0.3 + snomed_ok * 0.2 + con * 0.1, 4)


# ── Document acquisition and pipeline re-run ───────────────────────────────────

def try_nice_guideline() -> str | None:
    url = "https://www.nice.org.uk/guidance/cg191/chapter/1-Recommendations"
    try:
        import urllib.request
        with urllib.request.urlopen(url, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "header"]):
                tag.decompose()
            return soup.get_text(separator="\n", strip=True)
        except ImportError:
            # Basic regex strip as fallback
            text = re.sub(r"<[^>]+>", " ", html)
            text = re.sub(r"\s+", " ", text)
            return text.strip()
    except Exception as exc:
        log_json("WARN", "evaluate_chains", "nice_fetch_failed", str(exc))
        return None


def run_pipeline_on_doc(doc_path: Path, tag: str, env_path: str) -> Path | None:
    """
    Runs split → extract → link → build → decompose on doc_path.
    Returns path to the resulting reasoning_chains.json, or None on failure.
    """
    passages_path  = DATA_DIR / "docs" / f"{tag}_passages.json"
    triples_path   = DATA_DIR / f"extracted_triples_{tag}.json"
    linked_path    = DATA_DIR / f"linked_triples_{tag}.json"
    chains_dir     = RESULTS_DIR / f"chains_{tag}"

    def run(cmd: list[str]) -> bool:
        log_json("INFO", "evaluate_chains", "pipeline", " ".join(str(c) for c in cmd))
        result = subprocess.run(cmd, cwd=SCRIPT_DIR, capture_output=False)
        return result.returncode == 0

    steps = [
        [sys.executable, "split_passages.py",
         "--input", str(doc_path), "--output", str(passages_path)],
        [sys.executable, "extract_triples.py",
         "--input", str(passages_path), "--output", str(triples_path), "--env", env_path],
        [sys.executable, "link_entities.py",
         "--input", str(triples_path),
         "--snomed-graph", str(DATA_DIR / "snomed_graph.gpickle"),
         "--output", str(linked_path)],
        [sys.executable, "build_doc_graph.py",
         "--input", str(linked_path),
         "--snomed-graph", str(DATA_DIR / "snomed_graph.gpickle"),
         "--output-dir", str(DATA_DIR)],
        [sys.executable, "decompose_chains.py",
         "--doc-graph", str(DATA_DIR / "doc_graph_merged.gpickle"),
         "--motifs", str(DATA_DIR / "motifs.json"),
         "--output-dir", str(chains_dir)],
    ]

    for cmd in steps:
        if not run(cmd):
            log_json("ERROR", "evaluate_chains", "pipeline_step_failed", str(cmd[1]))
            return None

    chains_file = chains_dir / "reasoning_chains.json"
    return chains_file if chains_file.exists() else None


def acquire_and_run(env_path: str) -> tuple[Path, Path]:
    """Returns (chains_path, linked_triples_path) for the acquired document."""
    docs_dir = DATA_DIR / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    # Try NICE CAP guideline
    log_json("INFO", "evaluate_chains", "acquire", "Trying NICE CAP guideline...")
    text = try_nice_guideline()
    if text and len(text) > 5000:
        doc_path = docs_dir / "nice_cap.txt"
        doc_path.write_text(text)
        log_json("INFO", "evaluate_chains", "acquire",
                 f"NICE guideline fetched ({len(text)} chars)")
        chains_path = run_pipeline_on_doc(doc_path, "nice_cap", env_path)
        if chains_path and chains_path.exists():
            linked_path = DATA_DIR / "linked_triples_nice_cap.json"
            return chains_path, linked_path

    # Fall back to expanded synthetic document
    log_json("INFO", "evaluate_chains", "acquire",
             "NICE unavailable — using expanded 25-section synthetic document")
    doc_path = docs_dir / "pneumonia_expanded.txt"
    doc_path.write_text(EXPANDED_SYNTHETIC)
    chains_path = run_pipeline_on_doc(doc_path, "expanded", env_path)
    if chains_path and chains_path.exists():
        linked_path = DATA_DIR / "linked_triples_expanded.json"
        return chains_path, linked_path

    # Last resort: use original chains
    log_json("WARN", "evaluate_chains", "acquire",
             "Pipeline run failed — falling back to original chains")
    return (RESULTS_DIR / "chains" / "reasoning_chains.json",
            DATA_DIR / "linked_triples.json")


# ── Report formatting ──────────────────────────────────────────────────────────

def format_chain_report(rank: int, chain: dict, eval_result: dict,
                         dist: float, passed: bool, score: float) -> str:
    parts = [
        f"\n{'─' * 60}",
        f"CHAIN #{rank}  score={score:.3f}  snomed_dist={dist if dist != float('inf') else '∞'}  constraints={'PASS' if passed else 'FAIL'}",
        f"  Path: {' → '.join(chain.get('chain', []))}",
        f"  Steps:",
    ]
    for edge in chain.get("edges", []):
        parts.append(
            f"    {edge.get('source_term','?')} --{edge.get('rel_type','?')}--> "
            f"{edge.get('target_term','?')}"
        )
    parts.append(f"  Motif coverage: {chain.get('motif_coverage', 0):.0%}")
    parts.append(f"  Factual accuracy: {eval_result.get('factual_accuracy_rate', 'N/A')}")
    parts.append(f"  Coherent: {eval_result.get('clinical_coherence')} — {eval_result.get('coherence_explanation','')}")
    if eval_result.get("missing_steps"):
        parts.append(f"  Missing steps: {', '.join(str(s) for s in eval_result['missing_steps'])}")
    return "\n".join(parts)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chains",
                        default=str(RESULTS_DIR / "chains" / "reasoning_chains.json"))
    parser.add_argument("--triples", default=str(DATA_DIR / "linked_triples.json"))
    parser.add_argument("--snomed-graph", default=str(DATA_DIR / "snomed_graph.gpickle"))
    parser.add_argument("--output-dir", default=str(RESULTS_DIR / "chain_evaluation"))
    parser.add_argument("--env", default="oc-lrt/.env")
    parser.add_argument("--acquire", action="store_true",
                        help="Fetch a real document (or expand synthetic), run full pipeline, then evaluate")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Optionally acquire a bigger document and run pipeline ──────────────────
    if args.acquire:
        chains_path, triples_path = acquire_and_run(args.env)
    else:
        chains_path  = Path(args.chains)
        triples_path = Path(args.triples)

    chains  = json.loads(chains_path.read_text())
    triples = json.loads(triples_path.read_text()) if triples_path.exists() else []
    log_json("INFO", "evaluate_chains", "load",
             f"Loaded {len(chains)} chains, {len(triples)} triples")

    # ── Load SNOMED graph ──────────────────────────────────────────────────────
    G_snomed = None
    snomed_path = Path(args.snomed_graph)
    if snomed_path.exists():
        try:
            import pickle
            with snomed_path.open("rb") as f:
                G_snomed = pickle.load(f)
            log_json("INFO", "evaluate_chains", "snomed",
                     f"SNOMED graph loaded: {G_snomed.number_of_nodes()} nodes")
        except Exception as exc:
            log_json("WARN", "evaluate_chains", "snomed_load_failed", str(exc))

    # ── Load motifs for constraint checks ─────────────────────────────────────
    motifs_path = DATA_DIR / "motifs.json"
    motif_lookup: dict[str, dict] = {}
    if motifs_path.exists():
        motifs_list = json.loads(motifs_path.read_text())
        motif_lookup = {m["motif_id"]: m for m in motifs_list}

    # ── Gemini client ──────────────────────────────────────────────────────────
    client = setup_gemini(args.env)
    if not client:
        log_json("WARN", "evaluate_chains", "gemini",
                 "Gemini unavailable — LLM evaluation will return null values")

    # ── Evaluate each chain ────────────────────────────────────────────────────
    evaluated: list[dict] = []

    for i, chain in enumerate(chains):
        log_json("INFO", "evaluate_chains", "chain",
                 f"Evaluating chain {i + 1}/{len(chains)}: {chain.get('chain', [])}")

        # Gemini eval
        eval_result = evaluate_chain_gemini(chain, client) if client else {
            "factual_accuracy": [], "factual_accuracy_rate": None,
            "clinical_coherence": None, "coherence_explanation": "LLM skipped",
            "missing_steps": [],
        }

        # SNOMED distance
        node_ids = chain.get("node_ids", [])
        dist = snomed_distance(G_snomed, node_ids[0] if node_ids else None,
                               node_ids[-1] if len(node_ids) > 1 else None)

        # Constraint pass/fail
        con_result = validate_chain(chain, motif_lookup)

        score = quality_score(eval_result, dist, con_result.passed)

        evaluated.append({
            "chain": chain.get("chain"),
            "chain_length": chain.get("chain_length"),
            "motif_coverage": chain.get("motif_coverage"),
            "provenance_completeness": chain.get("provenance_completeness"),
            "evaluation": eval_result,
            "snomed_distance": dist if dist != float("inf") else None,
            "snomed_within_3_hops": dist <= 3,
            "constraint_passed": con_result.passed,
            "constraint_violations": [v.constraint for v in con_result.violations],
            "quality_score": score,
        })

    # ── Aggregate metrics ──────────────────────────────────────────────────────
    fa_rates  = [e["evaluation"]["factual_accuracy_rate"] for e in evaluated
                 if e["evaluation"]["factual_accuracy_rate"] is not None]
    coh_rates = [e["evaluation"]["clinical_coherence"] for e in evaluated
                 if e["evaluation"]["clinical_coherence"] is not None]
    dists     = [e["snomed_distance"] for e in evaluated if e["snomed_distance"] is not None]

    total = len(evaluated)
    report = {
        "total_chains_evaluated": total,
        "factual_accuracy_rate":  round(sum(fa_rates) / max(1, len(fa_rates)), 4) if fa_rates else None,
        "clinical_coherence_rate": round(sum(1 for c in coh_rates if c) / max(1, len(coh_rates)), 4) if coh_rates else None,
        "chains_with_missing_steps": sum(1 for e in evaluated if e["evaluation"].get("missing_steps")),
        "mean_snomed_distance":   round(sum(dists) / max(1, len(dists)), 2) if dists else None,
        "chains_within_3_hops":   sum(1 for e in evaluated if e.get("snomed_within_3_hops")),
        "constraint_pass_rates": {
            "all_pass":        sum(1 for e in evaluated if e["constraint_passed"]),
            "one_or_more_fail": sum(1 for e in evaluated if not e["constraint_passed"]),
        },
        "perfect_chains": sum(
            1 for e in evaluated
            if e["constraint_passed"]
            and e["evaluation"].get("factual_accuracy_rate") == 1.0
            and e["evaluation"].get("clinical_coherence") is True
            and (e.get("snomed_distance") or float("inf")) <= 3
        ),
    }

    write_json(out_dir / "chain_quality_report.json", report)
    write_json(out_dir / "chain_details.json", evaluated)

    # ── Best and worst chains ──────────────────────────────────────────────────
    ranked = sorted(evaluated, key=lambda e: e["quality_score"], reverse=True)
    best  = ranked[:10]
    worst = ranked[-10:][::-1]

    def write_chain_list(path: Path, chains_list: list[dict], title: str):
        lines = [title, "=" * 60]
        for rank, e in enumerate(chains_list, 1):
            # Find original chain dict to get edges
            orig = next(
                (c for c in chains if c.get("chain") == e["chain"]), {}
            )
            lines.append(format_chain_report(
                rank, orig, e["evaluation"],
                e.get("snomed_distance") or float("inf"),
                e["constraint_passed"], e["quality_score"],
            ))
        path.write_text("\n".join(lines) + "\n")

    write_chain_list(out_dir / "best_chains.txt",  best,
                     "BEST 10 CHAINS — for paper demonstration examples")
    write_chain_list(out_dir / "worst_chains.txt", worst,
                     "WORST 10 CHAINS — for paper limitations section")

    log_json("RESULT", "chains", "complete",
             "Chain evaluation complete",
             total=total,
             coherence_rate=report["clinical_coherence_rate"],
             accuracy_rate=report["factual_accuracy_rate"],
             perfect_chains=report["perfect_chains"])

    print(f"\nResults → {out_dir}/")
    print(f"  Chains evaluated:      {total}")
    print(f"  Factual accuracy:      {report['factual_accuracy_rate']}")
    print(f"  Clinical coherence:    {report['clinical_coherence_rate']}")
    print(f"  Within 3 SNOMED hops:  {report['chains_within_3_hops']}")
    print(f"  Constraint pass:       {report['constraint_pass_rates']['all_pass']}/{total}")
    print(f"  Perfect chains:        {report['perfect_chains']}")


if __name__ == "__main__":
    main()
