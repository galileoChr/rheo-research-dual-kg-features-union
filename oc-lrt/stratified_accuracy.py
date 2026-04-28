"""
Stratified accuracy analysis: does retrieval quality scale with clinical distinguishability?

Uses 5-fold cross-validation with a linear projection (lstsq) to avoid the in-sample
overfitting problem — training and evaluation are always on disjoint sets.

Trial 9 MLP weights were not persisted; the linear projection gives an honest stratification
pattern and runs locally without GPU.

Usage:
    python stratified_accuracy.py [--extractions-dir ...] [--embeddings-dir ...]
                                  [--distinguishability ...] [--output-dir ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

LOCAL_ROOT = Path(__file__).parent
N_FOLDS = 5
RANDOM_SEED = 42

TIERS = [
    ("tier_1_unique",            0.8, 1.01),
    ("tier_2_moderate",          0.6, 0.8),
    ("tier_3_some_overlap",      0.4, 0.6),
    ("tier_4_high_overlap",      0.2, 0.4),
    ("tier_5_indistinguishable", 0.0, 0.2),
]


def log(level: str, step: str, msg: str, **kw) -> None:
    import datetime
    rec = {"ts": datetime.datetime.utcnow().isoformat() + "Z",
           "level": level, "module": "stratified", "step": step, "msg": msg}
    rec.update(kw)
    print(json.dumps(rec), file=sys.stderr, flush=True)


def spearmanr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Spearman rho + approximate p-value (no scipy required)."""
    n = len(x)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean(); ry -= ry.mean()
    rho = float((rx * ry).sum() / (np.sqrt((rx**2).sum()) * np.sqrt((ry**2).sum()) + 1e-12))
    t = rho * np.sqrt(max(n - 2, 1) / max(1 - rho**2, 1e-10))
    import math
    p = 1.0 - float(math.erf(abs(t) / math.sqrt(2)))
    return rho, p


def main(args: argparse.Namespace) -> None:
    ext_dir   = Path(args.extractions_dir)
    emb_dir   = Path(args.embeddings_dir)
    dist_path = Path(args.distinguishability)
    out_dir   = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    log("INFO", "load", "Loading residual stream extractions (layer 26, isolation)")
    H_raw = np.load(ext_dir / "layer_26.npy").astype(np.float32)
    H_raw = np.nan_to_num(H_raw, nan=0.0, posinf=0.0, neginf=0.0)
    H_n   = H_raw / (np.linalg.norm(H_raw, axis=1, keepdims=True) + 1e-8)

    log("INFO", "load", "Loading SNOMED clinical embeddings")
    D_raw = np.load(emb_dir / "embeddings_clinical.npy").astype(np.float32)
    D_raw = np.nan_to_num(D_raw)
    D_n   = D_raw / (np.linalg.norm(D_raw, axis=1, keepdims=True) + 1e-8)

    log("INFO", "load", "Loading distinguishability scores")
    dist_records = json.loads(dist_path.read_text())
    dist_arr = np.array([r["distinguishability"] for r in dist_records], dtype=np.float32)
    tags     = [r["semantic_tag"] for r in dist_records]
    terms    = [r["preferred_term"] for r in dist_records]
    nn_terms = [r["nearest_neighbor_term"] for r in dist_records]

    n = len(H_n)
    assert n == len(D_n) == len(dist_arr), "Shape mismatch"
    log("INFO", "load", f"Loaded {n} concepts", H_shape=list(H_n.shape), D_shape=list(D_n.shape))

    # ── 5-fold cross-validated linear projection ──────────────────────────────
    # Fitting and evaluating on the same data gives ~100% accuracy (memorisation).
    # 5-fold CV: W fitted on 4000 concepts, evaluated on 1000 held-out concepts.
    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.permutation(n)
    fold_size = n // N_FOLDS

    ranks               = np.zeros(n, dtype=np.int32)
    sim_to_target       = np.zeros(n, dtype=np.float32)
    sim_to_nearest_neg  = np.zeros(n, dtype=np.float32)

    log("INFO", "cv", f"Starting {N_FOLDS}-fold cross-validated evaluation")
    for fold in range(N_FOLDS):
        test_start = fold * fold_size
        test_end   = test_start + fold_size if fold < N_FOLDS - 1 else n
        test_idx   = indices[test_start:test_end]
        train_idx  = np.concatenate([indices[:test_start], indices[test_end:]])

        W, _, _, _ = np.linalg.lstsq(H_n[train_idx], D_n[train_idx], rcond=None)
        W = W.astype(np.float32)

        P_test   = H_n[test_idx] @ W
        P_test_n = P_test / (np.linalg.norm(P_test, axis=1, keepdims=True) + 1e-8)
        Sims_test = P_test_n @ D_n.T                    # (test_size, 5000)

        # Vectorised rank computation — no Python loop needed
        target_sims = Sims_test[np.arange(len(test_idx)), test_idx]     # (test_size,)
        ranks[test_idx]              = (Sims_test > target_sims[:, None]).sum(axis=1) + 1
        sim_to_target[test_idx]      = target_sims
        Sims_copy = Sims_test.copy()
        Sims_copy[np.arange(len(test_idx)), test_idx] = -np.inf
        sim_to_nearest_neg[test_idx] = Sims_copy.max(axis=1)

        n_test = len(test_idx)
        fold_top5 = float((ranks[test_idx] <= 5).mean())
        log("INFO", "cv", f"Fold {fold+1}/{N_FOLDS} complete",
            n_test=n_test, fold_top5=round(fold_top5, 4))

    discrimination_margin = sim_to_target - sim_to_nearest_neg

    # ── Global accuracy ───────────────────────────────────────────────────────
    global_top1  = float((ranks <= 1).mean())
    global_top5  = float((ranks <= 5).mean())
    global_top10 = float((ranks <= 10).mean())
    log("RESULT", "global", "Global cross-validated retrieval accuracy",
        top1=round(global_top1, 6), top5=round(global_top5, 6), top10=round(global_top10, 6))

    # ── Spearman: distinguishability vs retrieval rank ────────────────────────
    rho, pval = spearmanr(dist_arr, -ranks.astype(float))
    log("RESULT", "spearman", "Spearman rho (distinguishability vs −rank)",
        rho=round(rho, 4), p_approx=round(pval, 6))

    # ── Tier-stratified accuracy ──────────────────────────────────────────────
    tier_results: dict = {}
    all_tags = sorted(set(tags))
    Sims_full = None   # built lazily for case analysis

    for tier_name, lo, hi in TIERS:
        mask = (dist_arr >= lo) & (dist_arr < hi)
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            continue

        t_top1  = float((ranks[idxs] <= 1).mean())
        t_top5  = float((ranks[idxs] <= 5).mean())
        t_top10 = float((ranks[idxs] <= 10).mean())
        t_sim_t = float(sim_to_target[idxs].mean())
        t_sim_n = float(sim_to_nearest_neg[idxs].mean())
        t_margin= float(discrimination_margin[idxs].mean())

        by_tag = {}
        for tag in all_tags:
            tag_i = idxs[[j for j, i in enumerate(idxs) if tags[i] == tag]]
            if len(tag_i):
                by_tag[tag] = {"n": len(tag_i),
                               "top5": round(float((ranks[tag_i] <= 5).mean()), 6)}

        tier_results[tier_name] = {
            "distinguishability_range": [lo, min(hi, 1.0)],
            "n_concepts": int(len(idxs)),
            "top1":  round(t_top1,  6),
            "top5":  round(t_top5,  6),
            "top10": round(t_top10, 6),
            "mean_sim_to_target":      round(t_sim_t,  6),
            "mean_sim_to_nearest_neg": round(t_sim_n,  6),
            "discrimination_margin":   round(t_margin, 6),
            "by_semantic_tag": by_tag,
        }
        log("RESULT", "tier", f"Tier: {tier_name}",
            tier=tier_name, n=int(len(idxs)),
            top1=round(t_top1, 4), top5=round(t_top5, 4),
            top10=round(t_top10, 4), margin=round(t_margin, 4))

    # ── Hypothesis decision ───────────────────────────────────────────────────
    tier1_top5 = tier_results.get("tier_1_unique", {}).get("top5", 0.0)
    ratio = tier1_top5 / global_top5 if global_top5 > 0 else 0.0
    if rho > 0.3 and ratio > 3.0:
        hypothesis = "CONFIRMED"
        reasoning  = (f"Spearman rho={rho:.3f} > 0.3 AND tier-1 top-5={tier1_top5:.4f} "
                      f"is {ratio:.1f}x global ({global_top5:.4f}).")
    elif rho > 0.15 or ratio > 2.0:
        hypothesis = "PARTIAL"
        reasoning  = (f"Spearman rho={rho:.3f}, tier-1 top-5={tier1_top5:.4f} "
                      f"({ratio:.1f}x global). Signal present but below CONFIRMED threshold.")
    else:
        hypothesis = "REJECTED"
        reasoning  = (f"Spearman rho={rho:.3f} ≤ 0.15 AND tier-1 top-5={tier1_top5:.4f} "
                      f"≤ 2x global. Distinguishability does not predict retrieval quality.")
    log("RESULT", "hypothesis", hypothesis, rho=round(rho, 4),
        tier1_top5=round(tier1_top5, 4), global_top5=round(global_top5, 4), reasoning=reasoning)

    # ── Save JSON ─────────────────────────────────────────────────────────────
    result = {
        "global": {"top1": round(global_top1, 6), "top5": round(global_top5, 6),
                   "top10": round(global_top10, 6), "n_concepts": n},
        "tiers": tier_results,
        "spearman_correlation": {"rho": round(rho, 6), "p_approx": round(pval, 8)},
        "hypothesis": hypothesis,
        "reasoning":  reasoning,
        "encoder_note": (f"5-fold CV linear projection (lstsq H_n→D_n). "
                         "Trial 9 MLP weights not persisted."),
    }
    out_json = out_dir / "stratified_results.json"
    out_json.write_text(json.dumps(result, indent=2))
    log("INFO", "save", "Saved stratified results", path=str(out_json))

    # ── Plots ─────────────────────────────────────────────────────────────────
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        tag_palette = ["#2196F3","#4CAF50","#FF9800","#E91E63","#9C27B0","#00BCD4","#FF5722"]
        tag_colors = {t: c for t, c in zip(all_tags, tag_palette)}

        # Scatter: distinguishability vs log(rank)
        fig, ax = plt.subplots(figsize=(10, 6))
        for tag in all_tags:
            ti = [i for i, t in enumerate(tags) if t == tag]
            ax.scatter(dist_arr[ti], ranks[ti], s=4, alpha=0.35,
                       label=tag, color=tag_colors.get(tag, "#888"))
        ax.set_yscale("log")
        # Trend line on log-rank
        finite = np.isfinite(np.log10(ranks.astype(float)))
        m, b = np.polyfit(dist_arr[finite], np.log10(ranks[finite].astype(float)), 1)
        xs = np.linspace(0, 1, 100)
        ax.plot(xs, 10**(m*xs + b), "k--", lw=1.5, label=f"trend (slope={m:.1f})")
        ax.set_xlabel("Distinguishability (0=indistinguishable, 1=unique)")
        ax.set_ylabel("Retrieval Rank of Correct Concept (log, 1=best)")
        ax.set_title(f"Concept Retrieval Rank vs Clinical Distinguishability (n={n}, 5-fold CV)")
        ax.legend(fontsize=7, markerscale=3)
        fig.savefig(out_dir / "distinguishability_vs_rank.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        # Bar: top-5 accuracy by tier
        fig, ax = plt.subplots(figsize=(9, 5))
        labels  = [t[0].replace("_", " ").title() for t in TIERS if t[0] in tier_results]
        top5s   = [tier_results[t[0]]["top5"] * 100 for t in TIERS if t[0] in tier_results]
        ns      = [tier_results[t[0]]["n_concepts"] for t in TIERS if t[0] in tier_results]
        xs = np.arange(len(labels))
        bars = ax.bar(xs, top5s, color="#2196F3", alpha=0.8, width=0.6)
        ax.axhline(0.1, color="red", ls="--", lw=1.2, label="Random chance (0.1%)")
        for bar, nc in zip(bars, ns):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                    f"n={nc}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(xs)
        ax.set_xticklabels([l.replace("Tier ", "Tier\n") for l in labels], fontsize=8)
        ax.set_ylabel("Top-5 Retrieval Accuracy (%)")
        ax.set_title("Top-5 Retrieval Accuracy by Distinguishability Tier (5-fold CV)")
        ax.legend()
        fig.savefig(out_dir / "accuracy_by_tier.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        log("INFO", "plot", "Plots saved", dir=str(out_dir))

    except ImportError:
        log("WARN", "plot", "matplotlib not available — skipping plots")

    # ── Case analysis (needs full Sims matrix — recompute with full W) ────────
    log("INFO", "cases", "Building full similarity matrix for case analysis")
    W_full, _, _, _ = np.linalg.lstsq(H_n, D_n, rcond=None)
    P_full   = H_n @ W_full.astype(np.float32)
    P_full_n = P_full / (np.linalg.norm(P_full, axis=1, keepdims=True) + 1e-8)
    Sims_full = P_full_n @ D_n.T                                          # (5000, 5000)

    sorted_by_rank = np.argsort(ranks)
    case_path = out_dir / "case_analysis.txt"

    with open(case_path, "w") as f:
        def w(line=""):
            f.write(line + "\n")

        w("=" * 78)
        w("OC-LRT STRATIFIED ACCURACY — CASE ANALYSIS")
        w(f"Encoder: 5-fold CV linear projection (lstsq).  Global top-5: {global_top5*100:.3f}%")
        w(f"Hypothesis: {hypothesis}")
        w(f"Reasoning:  {reasoning}")
        w("=" * 78)

        w("\n## TOP 20 BEST-RETRIEVED CONCEPTS (by cross-validated rank)")
        w("-" * 78)
        for pos, i in enumerate(sorted_by_rank[:20]):
            w(f"\n[{pos+1:2d}] CV-rank={ranks[i]}  dist={dist_arr[i]:.3f}  tag={tags[i]}")
            w(f"      {terms[i]}")
            w(f"      Nearest neighbor: {nn_terms[i]} (overlap={1-dist_arr[i]:.3f})")
            top5_j = np.argsort(Sims_full[i])[-5:][::-1]
            for k, j in enumerate(top5_j):
                mark = " ← CORRECT" if j == i else ""
                w(f"      {k+1}. {terms[j][:62]}  ({Sims_full[i,j]:.4f}){mark}")

        w("\n\n## TOP 20 WORST-RETRIEVED (distinguishability > 0.5, by CV rank)")
        w("-" * 78)
        high_mask = dist_arr > 0.5
        high_idxs = np.where(high_mask)[0]
        worst20 = high_idxs[np.argsort(ranks[high_idxs])[-20:][::-1]]
        for pos, i in enumerate(worst20):
            w(f"\n[{pos+1:2d}] CV-rank={ranks[i]}  dist={dist_arr[i]:.3f}  tag={tags[i]}")
            w(f"      {terms[i]}")
            top5_j = np.argsort(Sims_full[i])[-5:][::-1]
            for k, j in enumerate(top5_j):
                mark = " ← CORRECT" if j == i else ""
                w(f"      {k+1}. {terms[j][:62]}  ({Sims_full[i,j]:.4f}){mark}")

        w("\n\n## TOP 10 INDISTINGUISHABLE PAIRS (nearest_neighbor_overlap > 0.9)")
        w("-" * 78)
        shown = 0
        seen: set = set()
        for i, rec in enumerate(dist_records):
            if rec["nearest_neighbor_overlap"] < 0.9:
                continue
            nn_sctid = rec["nearest_neighbor_sctid"]
            j_cands = [j for j, r in enumerate(dist_records) if r["sctid"] == nn_sctid]
            if not j_cands:
                continue
            j = j_cands[0]
            key = tuple(sorted([i, j]))
            if key in seen:
                continue
            seen.add(key)
            w(f"\n[{shown+1}] overlap={rec['nearest_neighbor_overlap']:.4f}")
            w(f"    A [{i:4d}] {terms[i][:68]}")
            w(f"    B [{j:4d}] {terms[j][:68]}")
            shown += 1
            if shown >= 10:
                break

    log("INFO", "save", "Saved case analysis", path=str(case_path))

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print(f"HYPOTHESIS: {hypothesis}")
    print(f"Reasoning:  {reasoning}")
    print(f"\nGlobal (5-fold CV):  top-1={global_top1*100:.3f}%  top-5={global_top5*100:.3f}%")
    print(f"Random chance:       top-5=0.100%")
    print(f"Spearman rho: {rho:.4f}  p≈{pval:.2e}")
    print(f"\n{'Tier':<30s} {'n':>6}  {'top-5':>7}  {'margin':>8}")
    print(f"  {'-'*55}")
    for tier_name, lo, hi in TIERS:
        if tier_name not in tier_results:
            continue
        t = tier_results[tier_name]
        print(f"  {tier_name:<28s} {t['n_concepts']:>6}  {t['top5']*100:>6.3f}%  {t['discrimination_margin']:>8.4f}")
    print(f"\nOutputs → {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extractions-dir",    default=str(LOCAL_ROOT / "extractions_5k_iso"))
    parser.add_argument("--embeddings-dir",     default=str(LOCAL_ROOT / "embeddings_5k"))
    parser.add_argument("--distinguishability", default=str(LOCAL_ROOT / "results" / "distinguishability_scores.json"))
    parser.add_argument("--output-dir",         default=str(LOCAL_ROOT / "results" / "stratified"))
    main(parser.parse_args())
