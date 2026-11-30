import os
import numpy as np, pandas as pd
from scipy.stats import binomtest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PO = os.path.join(ROOT, "Results", "control_analyses")
MAIN = ["Obesity", "Abdominal_Obesity", "Diabetes", "Dyslipidemia", "Hypertriglyceridemia", "Liver_Dysfunction",
        "Hypertension"]
EXPL = ["CKD", "COPD"]
SEEDS = [42, 1, 2, 3, 4]
lines = []


def say(*a):
    s = " ".join(str(x) for x in a); lines.append(s); print(s)


def sign(delta):
    d = pd.Series(delta).dropna(); nz = d[d != 0]; k = int((nz > 0).sum())
    return k, len(d), float(d.mean()), float(binomtest(k, len(nz), 0.5).pvalue)


f = pd.read_csv(os.path.join(PO, "folds.csv"))
w = f.pivot_table(index=["seed", "disease", "fold"], columns="model", values="auroc")

s42 = w.loc[42]
pc_delta = (s42["nongenetic_prs_pc"] - s42["nongenetic_pc"]).loc[MAIN]
k, n, m, p = sign(pc_delta)
say(f"[pc] nongenetic_prs_pc - nongenetic_pc: {k}/{n}, mean {m:+.4f}, p = {p:.4g}")
kc, nc, mc, pc_ = sign((s42["nongenetic_pc"] - s42["nongenetic"]).loc[MAIN])
say(f"[pc] descriptive nongenetic_pc - nongenetic: {kc}/{nc}, mean {mc:+.4f}, p = {pc_:.3f}")
rows = []
for d in MAIN + EXPL:
    x = s42.loc[d]
    rows.append(dict(disease=d, nongenetic=x["nongenetic"].mean(), nongenetic_prs=x["nongenetic_prs"].mean(), nongenetic_pc=x["nongenetic_pc"].mean(), nongenetic_prs_pc=x["nongenetic_prs_pc"].mean(),
                     nongenetic_prs_minus_nongenetic=(x["nongenetic_prs"] - x["nongenetic"]).mean(), nongenetic_prs_pc_minus_nongenetic_pc=(x["nongenetic_prs_pc"] - x["nongenetic_pc"]).mean(),
                     folds_nongenetic_prs_pc_higher=int(((x["nongenetic_prs_pc"] - x["nongenetic_pc"]) > 0).sum()),
                     nongenetic_pc_minus_nongenetic=(x["nongenetic_pc"] - x["nongenetic"]).mean()))
pc_tab = pd.DataFrame(rows); pc_tab.to_csv(os.path.join(PO, "pc_adjustment.csv"), index=False, lineterminator="\n")
say(pc_tab.round(4).to_string(index=False))

rows = []
for d in MAIN + EXPL:
    x = s42.loc[d]
    rows.append(dict(disease=d, prs_only=x["prs_only"].mean(), folds_above_0_5=int((x["prs_only"] > 0.5).sum()), nongenetic=x["nongenetic"].mean(),
                     prs_only_ge_nongenetic=bool(x["prs_only"].mean() >= x["nongenetic"].mean()), age_sex=x["age_sex"].mean(), age_sex_prs=x["age_sex_prs"].mean()))
prsonly_tab = pd.DataFrame(rows); prsonly_tab.to_csv(os.path.join(PO, "prs_only.csv"), index=False, lineterminator="\n")
main_tab = prsonly_tab.set_index("disease").loc[MAIN]
say(f"[prs-only] PRS-only AUROC, seven diseases: {main_tab.prs_only.min():.3f} to {main_tab.prs_only.max():.3f}; "
    f"prs_only >= nongenetic in: {list(main_tab.index[main_tab.prs_only_ge_nongenetic]) or 'none'}")
say(prsonly_tab.round(4).to_string(index=False))

rows = []
for s in SEEDS:
    part_delta = (w.loc[s]["nongenetic_prs"] - w.loc[s]["nongenetic"]).loc[MAIN]
    k, n, m, p = sign(part_delta)
    rows.append(dict(seed=s, folds_nongenetic_prs_higher=k, n=n, mean_nongenetic_prs_minus_nongenetic=m,
                     diseases_positive=int((part_delta.groupby("disease").mean() > 0).sum())))
part_tab = pd.DataFrame(rows); part_tab.to_csv(os.path.join(PO, "partitions.csv"), index=False, lineterminator="\n")
ms = part_tab.mean_nongenetic_prs_minus_nongenetic.values; M = float(ms.mean())
say(f"[partitions] mean difference by partition: " + ", ".join(f"seed {s}: {v:+.4f}" for s, v in zip(SEEDS, ms)))
say(f"[partitions] mean {M:+.4f}, range {ms.min():+.4f} to {ms.max():+.4f}")
say(part_tab.round(4).to_string(index=False))
dd = (w["nongenetic_prs"] - w["nongenetic"]).reset_index(name="delta")
by = dd.groupby(["disease", "seed"]).delta.mean().unstack("seed")[SEEDS]
part_dis = pd.DataFrame({"mean_25_folds": dd.groupby("disease").delta.mean(), "partitions_positive": (by > 0).sum(axis=1),
                    "min_partition": by.min(axis=1), "max_partition": by.max(axis=1)}).loc[MAIN + EXPL]
part_dis = part_dis.join(by.add_prefix("seed_"))
part_dis.to_csv(os.path.join(PO, "partitions_by_disease.csv"), lineterminator="\n")
say(part_dis.round(4).to_string())
mm = w.groupby("disease")[["age_sex", "age_sex_pc", "age_sex_prs", "prs_only", "nongenetic", "nongenetic_prs"]].mean().loc[MAIN + EXPL]
mm["age_sex_prs_minus_nongenetic"] = mm.age_sex_prs - mm.nongenetic; mm["nongenetic_prs_minus_age_sex_prs"] = mm.nongenetic_prs - mm.age_sex_prs
mm42 = s42.groupby("disease")[["age_sex_prs", "nongenetic"]].mean().loc[MAIN + EXPL]
mm["age_sex_prs_minus_nongenetic_seed42"] = mm42.age_sex_prs - mm42.nongenetic
mm["same_sign_as_seed42"] = np.sign(mm.age_sex_prs_minus_nongenetic) == np.sign(mm.age_sex_prs_minus_nongenetic_seed42)
mm.to_csv(os.path.join(PO, "partitions_models_by_disease.csv"), lineterminator="\n")
say("[partitions] five-partition means by disease (descriptive)"); say(mm.round(4).to_string())
open(os.path.join(PO, "summary.txt"), "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
