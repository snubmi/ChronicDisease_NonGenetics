import io
import os

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

D = "Data/enrichr/"
BG = 20000


lib = {}
for line in io.open(D + "GWAS_Catalog_2023.gmt", encoding="utf-8"):
    p = line.rstrip("\n").split("\t")
    genes = {g.split(",")[0].strip().upper() for g in p[2:] if g.strip()}
    if genes:
        lib[p[0]] = genes
print("library terms:", len(lib))

genes = pd.read_csv(D + "mapped_genes_0.99.csv")


def bh(p):
    p = np.asarray(p)
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


rows = []
for dis in genes.columns:
    raw = genes[dis].dropna().astype(str).str.strip()
    gl = {g.upper() for g in raw if g}
    n = len(gl)
    res = []
    for term, gs in lib.items():
        a = len(gl & gs)
        m = len(gs)
        p = hypergeom.sf(a - 1, BG, m, n) if a > 0 else 1.0
        b, c, d = m - a, n - a, BG - m - n + a
        orr = (a * d) / (b * c) if b * c > 0 else np.inf
        res.append((term, a, m, p, orr))
    r = pd.DataFrame(res, columns=["term", "overlap", "term_size", "p", "odds_ratio"])
    r["q_all_terms"] = bh(r.p.values)
    hit = r.overlap > 0
    r["q_overlap_terms"] = np.nan
    r.loc[hit, "q_overlap_terms"] = bh(r.loc[hit, "p"].values)
    r.insert(0, "disease", dis)
    r.insert(1, "n_genes_entries", len(raw))
    r.insert(2, "n_genes_distinct", n)
    rows.append(r)
allr = pd.concat(rows, ignore_index=True)
os.makedirs("Results", exist_ok=True)
allr[allr.overlap > 0].sort_values(["disease", "p"]).to_csv("Results/gwas_catalog_enrichment.csv", index=False, lineterminator="\n")
