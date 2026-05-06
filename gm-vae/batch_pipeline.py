"""
Batch pipeline: fetch PMC articles, run full pipeline in parallel, evaluate chains.
Usage: python3 batch_pipeline.py
"""
import os, sys, json, time, subprocess, urllib.request, re, concurrent.futures
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
DATA_DIR   = SCRIPT_DIR / "data" / "docs"
RESULTS_DIR = SCRIPT_DIR / "results"

# Load Gemini key from .env
env_path = SCRIPT_DIR.parent / "oc-lrt" / ".env"
if env_path.exists():
    for line in env_path.read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="):
            os.environ["GEMINI_API_KEY"] = line.split("=", 1)[1].strip().strip('"')

ARTICLES = [
    {
        "pmcid": "2249616",
        "tag": "levy2008_sepsis_guidelines",
        "title": "Surviving Sepsis Campaign: international guidelines for management of severe sepsis and septic shock",
        "authors": "Dellinger RP et al.",
        "journal": "Intensive Care Med",
        "year": "2008",
        "domain": "Sepsis",
        "url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC2249616/",
    },
    {
        "pmcid": "7597755",
        "tag": "weiss2020_pediatric_sepsis",
        "title": "Surviving Sepsis Campaign: Pediatric Sepsis in the Era of Coronavirus Disease 2019",
        "authors": "Weiss SL et al.",
        "journal": "Pediatr Crit Care Med",
        "year": "2020",
        "domain": "Sepsis",
        "url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7597755/",
    },
    {
        "pmcid": "11537231",
        "tag": "reddy2024_hfpef",
        "title": "Heart failure with preserved ejection fraction management: a systematic review of clinical practice guidelines",
        "authors": "Reddy YNV et al.",
        "journal": "Eur Heart J Qual Care Clin Outcomes",
        "year": "2024",
        "domain": "Heart Failure",
        "url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11537231/",
    },
    {
        "pmcid": "10256423",
        "tag": "kalantar2023_ckd",
        "title": "Comprehensive review of current management guidelines of chronic kidney disease",
        "authors": "Kalantar-Zadeh K et al.",
        "journal": "Medicine (Baltimore)",
        "year": "2023",
        "domain": "Kidney Disease",
        "url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10256423/",
    },
    {
        "pmcid": "9324914",
        "tag": "pastori2022_afib",
        "title": "Use of thromboprophylaxis guidelines and risk stratification tools in atrial fibrillation",
        "authors": "Pastori D et al.",
        "journal": "J Eval Clin Pract",
        "year": "2022",
        "domain": "Atrial Fibrillation",
        "url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9324914/",
    },
    {
        "pmcid": "12971116",
        "tag": "saha2025_cardiovascular",
        "title": "National Heart Center/Saudi Heart Association 2025 Guidelines for Cardiovascular Diseases",
        "authors": "Al-Shehri A et al.",
        "journal": "Saudi Med J",
        "year": "2025",
        "domain": "Cardiovascular",
        "url": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12971116/",
    },
]


def _iter_text(elem) -> str:
    """Recursively collect text from an XML element, ignoring nested tags."""
    parts = []
    if elem.text:
        parts.append(elem.text.strip())
    for child in elem:
        parts.append(_iter_text(child))
        if child.tail:
            parts.append(child.tail.strip())
    return " ".join(p for p in parts if p)


def fetch_pmc_text(pmcid: str, tag: str) -> Path:
    """Fetch full-text XML from PMC and extract clean body paragraphs only."""
    out_path = DATA_DIR / f"{tag}.txt"
    if out_path.exists() and out_path.stat().st_size > 500:
        print(f"  [fetch] {tag}: already exists, skipping")
        return out_path

    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}&rettype=full&retmode=xml"
    print(f"  [fetch] {tag}: downloading PMC{pmcid}...")
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            raw = r.read().decode("utf-8", errors="replace")
    except Exception as e:
        print(f"  [fetch] {tag}: ERROR {e}")
        return None

    # Parse XML and walk only <body> sections — skip <front>, <back>, <ref-list>
    paragraphs = []
    try:
        root = ET.fromstring(raw)
        body = root.find(".//body")
        if body is None:
            raise ValueError("no <body> element")

        def walk_sections(node, section_name="Body"):
            title_el = node.find("title")
            if title_el is not None and title_el.text:
                section_name = title_el.text.strip()

            # Collect <p> elements directly in this section
            for p in node.findall("p"):
                text = re.sub(r"\s+", " ", _iter_text(p)).strip()
                if len(text) > 60:
                    # Chunk into ≤800 char passages
                    while len(text) > 800:
                        paragraphs.append(f"== {section_name} ==\n{text[:800]}")
                        text = text[800:]
                    paragraphs.append(f"== {section_name} ==\n{text}")

            # Recurse into sub-sections
            for sec in node.findall("sec"):
                walk_sections(sec, section_name)

        walk_sections(body)

    except Exception as e:
        print(f"  [fetch] {tag}: XML parse failed ({e}), falling back to text strip")
        text = re.sub(r"<[^>]+>", " ", raw)
        text = re.sub(r"&[a-z]+;", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        paragraphs = [f"== Full Text ==\n{text[i:i+800]}" for i in range(0, min(len(text), 8000), 800)]

    if not paragraphs:
        print(f"  [fetch] {tag}: no paragraphs extracted from XML body")
        return None

    # Cap at 14 sections — Gemini extraction does 1 API call/section + 1s sleep → ~14s minimum, stays within 480s timeout
    final = "\n\n".join(paragraphs[:14])
    out_path.write_text(final, encoding="utf-8")
    print(f"  [fetch] {tag}: saved {len(paragraphs[:14])} sections, {len(final)} chars")
    return out_path


def run_pipeline(article: dict) -> dict:
    """Run split→extract→link→graph→decompose→evaluate for one article."""
    tag   = article["tag"]
    doc   = DATA_DIR / f"{tag}.txt"
    env   = os.environ.copy()

    # (cmd, step_name, timeout_s, output_check)
    # output_check: path relative to SCRIPT_DIR — skip if it exists and has content
    steps = [
        (["python3", "split_passages.py",
          "--input",  str(doc),
          "--output", f"data/docs/{tag}_passages.json"],
         "split", 60, SCRIPT_DIR / f"data/docs/{tag}_passages.json"),
        (["python3", "extract_triples.py",
          "--input",        f"data/docs/{tag}_passages.json",
          "--output",       f"data/extracted_triples_{tag}.json",
          "--stats-output", f"data/extraction_stats_{tag}.json"],
         "extract", 720, SCRIPT_DIR / f"data/extracted_triples_{tag}.json"),
        (["python3", "link_entities.py",
          "--input",        f"data/extracted_triples_{tag}.json",
          "--snomed-graph", "data/snomed_graph.gpickle",
          "--output",       f"data/linked_triples_{tag}.json",
          "--stats-output", f"data/linking_stats_{tag}.json"],
         "link", 300, SCRIPT_DIR / f"data/linked_triples_{tag}.json"),
        (["python3", "build_doc_graph.py",
          "--input",        f"data/linked_triples_{tag}.json",
          "--snomed-graph", "data/snomed_graph.gpickle",
          "--output-dir",   f"data/graphs_{tag}"],
         "graph", 120, SCRIPT_DIR / f"data/graphs_{tag}/doc_graph_merged.gpickle"),
        (["python3", "decompose_chains.py",
          "--doc-graph",  f"data/graphs_{tag}/doc_graph_merged.gpickle",
          "--motifs",     "data/motifs.json",
          "--output-dir", f"results/chains_{tag}"],
         "decompose", 120, RESULTS_DIR / f"chains_{tag}/reasoning_chains.json"),
    ]

    for cmd, step_name, timeout_s, out_check in steps:
        if isinstance(out_check, Path) and out_check.exists() and out_check.stat().st_size > 100:
            print(f"  [{tag}] {step_name}: already done, skipping")
            continue
        print(f"  [{tag}] running {step_name}...")
        try:
            result = subprocess.run(cmd, cwd=str(SCRIPT_DIR), env=env,
                                    capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            print(f"  [{tag}] {step_name} TIMED OUT after {timeout_s}s")
            return {"tag": tag, "error": f"{step_name} timeout"}
        if result.returncode != 0:
            print(f"  [{tag}] {step_name} FAILED:\n{result.stderr[-600:]}")
            return {"tag": tag, "error": f"{step_name} failed"}

    # Evaluate chains
    chains_path = RESULTS_DIR / f"chains_{tag}" / "reasoning_chains.json"
    if not chains_path.exists():
        return {"tag": tag, "error": "no chains produced"}

    report_path = RESULTS_DIR / f"chain_evaluation_{tag}" / "chain_quality_report.json"
    if not (report_path.exists() and report_path.stat().st_size > 50):
        eval_cmd = ["python3", "evaluate_chains.py",
                    "--chains",      str(chains_path),
                    "--triples",     f"data/linked_triples_{tag}.json",
                    "--snomed-graph","data/snomed_graph.gpickle",
                    "--output-dir",  f"results/chain_evaluation_{tag}"]
        print(f"  [{tag}] running evaluate...")
        result = subprocess.run(eval_cmd, cwd=str(SCRIPT_DIR), env=env,
                                capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            print(f"  [{tag}] evaluate FAILED:\n{result.stderr[-400:]}")
    else:
        print(f"  [{tag}] evaluate: already done, skipping")

    # Read stats
    chain_stats_path = RESULTS_DIR / f"chains_{tag}" / "chain_stats.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    stats  = json.loads(chain_stats_path.read_text()) if chain_stats_path.exists() else {}

    return {
        "tag": tag,
        "total_chains": stats.get("total_chains", 0),
        "factual_accuracy": report.get("factual_accuracy_rate"),
        "coherence": report.get("clinical_coherence_rate"),
        "constraint_pass": report.get("constraint_pass_rates", {}).get("all_pass"),
    }


def copy_to_frontend(article: dict, stats: dict):
    """Copy pipeline outputs to frontend/public/gm-vae/{tag}/"""
    tag = article["tag"]
    src_triples = SCRIPT_DIR / "data" / f"linked_triples_{tag}.json"
    src_chains  = RESULTS_DIR / f"chains_{tag}" / "reasoning_chains.json"
    src_cstats  = RESULTS_DIR / f"chains_{tag}" / "chain_stats.json"
    src_details = RESULTS_DIR / f"chain_evaluation_{tag}" / "chain_details.json"

    fe_dir = SCRIPT_DIR.parent / "frontend" / "public" / "gm-vae" / tag
    fe_dir.mkdir(parents=True, exist_ok=True)

    for src, dst in [
        (src_triples, fe_dir / "linked_triples.json"),
        (src_chains,  fe_dir / "reasoning_chains.json"),
        (src_cstats,  fe_dir / "chain_stats.json"),
        (src_details, fe_dir / "chain_details.json"),
    ]:
        if src.exists():
            import shutil
            shutil.copy(src, dst)

    # Read extraction stats for meta
    extraction_stats_path = SCRIPT_DIR / "data" / f"extraction_stats_{tag}.json"
    linking_stats_path    = SCRIPT_DIR / "data" / f"linking_stats_{tag}.json"
    doc_graph_stats_path  = SCRIPT_DIR / "data" / f"graphs_{tag}" / "doc_graph_stats.json"

    ex = json.loads(extraction_stats_path.read_text()) if extraction_stats_path.exists() else {}
    lk = json.loads(linking_stats_path.read_text())    if linking_stats_path.exists()    else {}
    dg = json.loads(doc_graph_stats_path.read_text())  if doc_graph_stats_path.exists()  else {}

    # Compute predicate distribution from linked triples
    pred_dist: dict = {}
    if src_triples.exists():
        for t in json.loads(src_triples.read_text()):
            pred_dist[t["predicate"]] = pred_dist.get(t["predicate"], 0) + 1

    meta = {
        "id":                 tag,
        "title":              article["title"][:60],
        "subtitle":           f"{article['authors']} · {article['journal']}",
        "pmcid":              f"PMC{article['pmcid']}",
        "license":            "Open Access",
        "year":               article["year"],
        "domain":             article["domain"],
        "source_url":         article["url"],
        "passages":           ex.get("total_passages", 0),
        "triples":            ex.get("total_triples", 0),
        "entities_extracted": ex.get("total_entities", 0),
        "entities_linked":    lk.get("linked_to_snomed", 0),
        "link_rate":          round(lk.get("link_rate", 0), 3),
        "graph_nodes":        dg.get("merged_graph", {}).get("nodes", 0),
        "graph_edges":        dg.get("merged_graph", {}).get("edges", 0),
        "snomed_edges":       dg.get("merged_graph", {}).get("snomed_edges", 0),
        "predicate_distribution": pred_dist,
    }
    (fe_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"  [{tag}] frontend assets written to {fe_dir}")


if __name__ == "__main__":
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1: fetch all articles first (fast, no API)
    print("=== FETCHING ARTICLES ===")
    for a in ARTICLES:
        fetch_pmc_text(a["pmcid"], a["tag"])
        time.sleep(0.5)

    # Step 2: run pipelines in parallel (up to 3 at a time to respect rate limits)
    print("\n=== RUNNING PIPELINES (3 parallel) ===")
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        futures = {ex.submit(run_pipeline, a): a for a in ARTICLES}
        for f in concurrent.futures.as_completed(futures):
            r = f.result()
            results.append(r)
            a = futures[f]
            print(f"DONE [{a['tag']}]: {r}")

    # Step 3: copy to frontend
    print("\n=== COPYING TO FRONTEND ===")
    tag_to_result = {r["tag"]: r for r in results}
    for a in ARTICLES:
        if "error" not in tag_to_result.get(a["tag"], {"error": "no result"}):
            copy_to_frontend(a, tag_to_result[a["tag"]])

    print("\n=== SUMMARY ===")
    print(f"{'Tag':<35} {'Chains':>6} {'FA':>7} {'Coh':>7} {'Constr':>7}")
    for r in sorted(results, key=lambda x: x.get("total_chains", 0), reverse=True):
        if "error" in r:
            print(f"  {r['tag']:<35} ERROR: {r['error']}")
        else:
            fa  = f"{r['factual_accuracy']*100:.1f}%" if r.get('factual_accuracy') is not None else "?"
            coh = f"{r['coherence']*100:.1f}%"        if r.get('coherence') is not None else "?"
            cp  = str(r.get('constraint_pass', '?'))
            print(f"  {r['tag']:<35} {r['total_chains']:>6} {fa:>7} {coh:>7} {cp:>7}")
