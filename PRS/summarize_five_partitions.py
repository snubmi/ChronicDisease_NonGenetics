import os, sys
import numpy as np, pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W = os.path.join(ROOT, "Results")
OUT = os.path.join(W, "five_partitions")
MAIN = ["Obesity", "Abdominal_Obesity", "Diabetes", "Dyslipidemia", "Hypertriglyceridemia", "Liver_Dysfunction",
        "Hypertension"]
SEEDS = [42, 1, 2, 3, 4]
cols = ["seed", "disease", "fold", "model", "auroc"]
ph = pd.read_csv(os.path.join(W, "control_analyses", "folds.csv"))
ph = ph[ph.model.isin(["nongenetic", "nongenetic_prs"])][cols]
new = pd.read_csv(os.path.join(OUT, "folds.csv"))[cols]
assert len(new) == 4 * 45 * 2 and sorted(new.seed.unique()) == [1, 2, 3, 4]
m42 = pd.read_csv(os.path.join(W, "prs14_models", "folds.csv")).assign(seed=42)
c42 = pd.read_csv(os.path.join(W, "combined_score", "folds.csv")).assign(seed=42)
allf = pd.concat([ph, new, m42[m42.model == "prs14"][cols], c42[cols]])
A = allf.pivot_table(index=["seed", "disease", "fold"], columns="model", values="auroc")
assert A.notna().all().all() and len(A) == 5 * 45
chk = m42[m42.model.isin(["nongenetic", "nongenetic_prs"])].pivot_table(index=["disease", "fold"], columns="model", values="auroc")
assert np.abs(A.loc[42][["nongenetic", "nongenetic_prs"]].values - chk.loc[A.loc[42].index].values).max() < 1e-9

PAIRS = [("prs14", "nongenetic"), ("prs14", "nongenetic_prs"), ("combined_score", "nongenetic"), ("combined_score", "nongenetic_prs"), ("nongenetic_prs", "nongenetic")]
rows = []
for s in SEEDS:
    x = A.loc[s].loc[MAIN]
    r = {"seed": s}
    for m1, m0 in PAIRS:
        d = x[m1] - x[m0]
        r[f"{m1}-{m0}_mean"] = d.mean()
        r[f"{m1}-{m0}_pos"] = int((d > 0).sum())
        r[f"{m1}-{m0}_n"] = int((d != 0).sum())
        r[f"{m1}-{m0}_dis_pos"] = int((d.groupby("disease").mean() > 0).sum())
    rows.append(r)
bp = pd.DataFrame(rows).set_index("seed")
bp.to_csv(os.path.join(OUT, "by_partition.csv"), lineterminator="\n")
lines = ["== by partition, seven diseases x five folds (mean difference; folds with first model higher / nonzero; diseases with positive mean) =="]
for m1, m0 in PAIRS:
    k = f"{m1}-{m0}"
    lines.append(f"\n{m1} - {m0}")
    for s in SEEDS:
        lines.append(f"  seed {s:>2}: {bp.loc[s, k + '_mean']:+.4f}  {bp.loc[s, k + '_pos']}/{bp.loc[s, k + '_n']}  diseases {bp.loc[s, k + '_dis_pos']}/7")
    v = bp[k + "_mean"]
    lines.append(f"  five-partition mean {v.mean():+.4f} (range {v.min():+.4f} to {v.max():+.4f}); partitions with a positive mean {int((v > 0).sum())}/5")
dd = {f"{m1}-{m0}": (A[m1] - A[m0]).groupby(["disease", "seed"]).mean().unstack("seed")[SEEDS] for m1, m0 in PAIRS}
bd = pd.DataFrame({k: v.mean(1) for k, v in dd.items()})
for k, v in dd.items():
    bd[k + "_min"], bd[k + "_max"], bd[k + "_npos"] = v.min(1), v.max(1), (v > 0).sum(1)
bd = bd.loc[MAIN + ["CKD", "COPD"]]
bd.to_csv(os.path.join(OUT, "by_disease.csv"), lineterminator="\n")
lines.append("\n== by disease: five-partition mean difference (partitions with a positive mean) ==")
for d in bd.index:
    lines.append(f"{d:22s} " + "  ".join(f"{k} {bd.loc[d, k]:+.3f} ({int(bd.loc[d, k + '_npos'])}/5)" for k in dd))
m5 = A.groupby("disease")[["nongenetic", "nongenetic_prs", "prs14", "combined_score"]].mean().loc[MAIN + ["CKD", "COPD"]]
lines.append("\n== five-partition mean AUROC ==")
lines.append(m5.to_string(float_format=lambda v: f"{v:.3f}"))
txt = "\n".join(lines)
open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8", newline="\n").write(txt + "\n")
print(txt)
