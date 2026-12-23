"""End-to-end latent actions vs a reconstruction tokenizer's, paired.

Reads eval/<run>/{motion,motion_wrong_donors,transfer}.csv for two runs evaluated
with identical windows, donors and transfer targets (experiments/evaluation/eval_motion.py),
and reports per dataset / transfer cell:

    motion     joint error cm with correct, wrong and no actions
    transfer   Spearman rho between source and output dials, averaged over the
               five dials, for correct / wrong / none / same-body / naive retarget

Intervals: 95% percentile bootstrap over source sequences (1000 draws, seed
2026), resampled jointly for both runs so the difference B - A is paired.

    python experiments/evaluation/tokenizer_compare.py eval/ctrl_flow25k eval/tok_gen25k --out eval/tokenizer_compare
"""
import argparse, csv, os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

DIALS = ("energy", "travel", "level", "reach", "updown")


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def boot(seqs, stat, draws=1000, seed=2026):
    """stat(list of sequence ids) -> value. Returns estimate, lo, hi."""
    rng = np.random.default_rng(seed)
    est = stat(seqs)
    vals = [stat(list(rng.choice(seqs, len(seqs)))) for _ in range(draws)]
    vals = [v for v in vals if np.isfinite(v)]
    return est, np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def fmt(e, lo, hi, p=2):
    return f"{e:.{p}f} [{lo:.{p}f}, {hi:.{p}f}]"


def mean_rho(rows, dials=DIALS):
    out = []
    for d in dials:
        s = np.array([float(r[f"source_{d}"]) for r in rows])
        g = np.array([float(r[f"generated_{d}"]) for r in rows])
        ok = np.isfinite(s) & np.isfinite(g)
        if ok.sum() < 4 or np.std(s[ok]) == 0 or np.std(g[ok]) == 0:
            return np.nan
        out.append(spearmanr(s[ok], g[ok])[0])
    return float(np.mean(out))


def by_seq(rows):
    d = defaultdict(list)
    for r in rows:
        d[r["sequence_id"]].append(r)
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a"); p.add_argument("b")
    p.add_argument("--names", nargs=2, default=["end to end (no decoder)", "reconstruction tokenizer"])
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    A, B = args.names
    lines, table = [], []

    # ---- motion: joint error with correct / no / wrong actions
    lines.append(f"## Joint error, cm (lower is better). {A} vs {B}; difference = {B} - {A}\n")
    lines.append(f"| Dataset | Actions | {A} | {B} | Difference |")
    lines.append("|---|---|---|---|---|")
    mot = {k: read(f"{d}/motion.csv") + read(f"{d}/motion_wrong_donors.csv") for k, d in (("a", args.a), ("b", args.b))}
    for ds in ("aistpp", "finedance", "motorica", "lafan1", "100style"):
        for cond in ("correct", "wrong", "none"):
            ra = by_seq([r for r in mot["a"] if r["dataset"] == ds and r["condition"] == cond])
            rb = by_seq([r for r in mot["b"] if r["dataset"] == ds and r["condition"] == cond])
            seqs = sorted(set(ra) & set(rb))
            if not seqs:
                continue
            seq_mean = lambda rr, s: np.mean([float(r["joint_cm"]) for r in rr[s]])
            fa = lambda ss: np.mean([seq_mean(ra, s) for s in ss])
            fb = lambda ss: np.mean([seq_mean(rb, s) for s in ss])
            ea, eb = boot(seqs, fa), boot(seqs, fb)
            ed = boot(seqs, lambda ss: fb(ss) - fa(ss))
            lines.append(f"| {ds} | {cond} | {fmt(*ea, 1)} | {fmt(*eb, 1)} | {fmt(*ed, 1)} |")
            table.append(dict(table="motion", subset=ds, condition=cond, metric="joint_cm",
                              a=ea[0], a_lo=ea[1], a_hi=ea[2], b=eb[0], b_lo=eb[1], b_hi=eb[2],
                              diff=ed[0], diff_lo=ed[1], diff_hi=ed[2], n_sequences=len(seqs)))

    # ---- transfer: mean rho over dials, and per dial for correct actions
    tr = {"a": read(f"{args.a}/transfer.csv"), "b": read(f"{args.b}/transfer.csv")}
    cells = sorted({(r["dataset"], r["transfer_target"]) for r in tr["a"]})
    lines.append("\n## Transfer: Spearman rho, source vs output dials, mean of five (higher is better)\n")
    lines.append(f"| Source -> body | Actions | {A} | {B} | Difference |")
    lines.append("|---|---|---|---|---|")
    perdial = []
    for src, tgt in cells:
        for cond in ("correct", "same_body", "wrong", "none", "naive_retarget"):
            ra = by_seq([r for r in tr["a"] if (r["dataset"], r["transfer_target"]) == (src, tgt) and r["condition"] == cond])
            rb = by_seq([r for r in tr["b"] if (r["dataset"], r["transfer_target"]) == (src, tgt) and r["condition"] == cond])
            seqs = sorted(set(ra) & set(rb))
            if len(seqs) < 4:
                continue
            fa = lambda ss: mean_rho([r for s in ss for r in ra[s]])
            fb = lambda ss: mean_rho([r for s in ss for r in rb[s]])
            ea, eb = boot(seqs, fa), boot(seqs, fb)
            ed = boot(seqs, lambda ss: fb(ss) - fa(ss))
            lines.append(f"| {src} -> {tgt} | {cond} | {fmt(*ea)} | {fmt(*eb)} | {fmt(*ed)} |")
            table.append(dict(table="transfer", subset=f"{src}->{tgt}", condition=cond, metric="rho_mean",
                              a=ea[0], a_lo=ea[1], a_hi=ea[2], b=eb[0], b_lo=eb[1], b_hi=eb[2],
                              diff=ed[0], diff_lo=ed[1], diff_hi=ed[2], n_sequences=len(seqs)))
            if cond == "correct":
                for d in DIALS:
                    perdial.append((f"{src} -> {tgt}", d, mean_rho([r for s in seqs for r in ra[s]], (d,)),
                                    mean_rho([r for s in seqs for r in rb[s]], (d,))))
    lines.append(f"\n## Transfer with correct actions, per dial (rho): {A} / {B}\n")
    lines.append("| Source -> body | " + " | ".join(DIALS) + " |")
    lines.append("|---|" + "---|" * len(DIALS))
    for cell in dict.fromkeys(c for c, *_ in perdial):
        vals = {d: (a, b) for c, d, a, b in perdial if c == cell}
        lines.append(f"| {cell} | " + " | ".join(f"{vals[d][0]:.2f} / {vals[d][1]:.2f}" for d in DIALS) + " |")

    open(f"{args.out}/claim2_tokenizer.md", "w").write("\n".join(lines) + "\n")
    with open(f"{args.out}/claim2_tokenizer.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader(); w.writerows(table)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
