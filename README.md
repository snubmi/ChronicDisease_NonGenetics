# Chronic disease classification using genetic and non-genetic health-related factors: the Korea 4K cohort study

Minkyung Choi†, Byungwook Oh†, Anna Docherty, Hyeim Jung, Seonggyun Han\*, Younghee Lee\*

\*Corresponding authors  
†Equal contribution

This repository contains the scripts used in the paper for nested cross-validation models, polygenic risk score (PRS) analysis and GWAS Catalog enrichment analysis.

## Modeling code organization

- nested_cv.py: Main nested cross-validation pipeline with non-genetic, genetic and integrated models
- nested_cv_shap.py: SHAP values of the integrated model
- nongenetic_exclude_selfreport.py: Non-genetic model without self-reported diagnoses
- integrated_shap.py: SHAP values of the integrated model without self-reported diagnoses
- integrated_feature_counts.py: Number of non-genetic features within 99% of total SHAP
- category_shap.py: Feature-level SHAP values of the integrated model for the category analysis
- category_shap_share.py: SHAP share of each feature category across diseases
- genetic_full_sample_vs_nested.py: Variant selection on the full sample vs. within training folds
- nongenetic_fold_preprocessing.py: Imputation and PCA within training folds, and repeated cross-validation for CKD and COPD
- permutation_test_ckd.py: Label permutation test for CKD
- supplementary_metrics.py: AUPRC, Brier score and calibration
- genotype_coding.py: Comparison of three genotype codings
- mlp_comparison.py: Comparison of LightGBM and a multilayer perceptron (environment variable FEATSET=primary or all)

## PRS code organization

- prep_prscs_inputs.py, run_prscs.sh: PRS-CS weights for 14 traits
- prep_scoring_inputs.py, score_prs.sh: PRS calculation (PRS-CS and C+T)
- prs_models.py: Models with and without PRS
- summarize_prs_models.py: Summary and paired comparisons of prs_models.py results (run after mlp_comparison.py with FEATSET=primary and all)
- prs_descriptive.py: Odds ratio, quintile prevalence and incremental R-squared of each PRS
- cross_prs_or.py: Odds ratios of all 14 PRS for each disease
- prs14_models.py: Non-genetic model with the 14 PRS
- threshold_metrics.py: Threshold-based metrics
- prs_permutation.py: Permuted PRS test
- control_analyses.py, summarize_controls.py: PC adjustment, PRS-only model and four additional data partitions
- combined_score_models.py, summarize_combined_score.py: Non-genetic model with a combined PRS
- five_partitions.py, summarize_five_partitions.py: 14-PRS and combined-score models over five data partitions

## Enrichment code organization

- gwas_catalog_enrichment.py: GWAS Catalog enrichment of genes mapped from the selected variants with dbSNP

## Execution

Run scripts from the repository root. Input files are read from Data/ and results are written to Results/. PLINK 2.0 (v2.00a6LM) is required for the genetic models and PRS calculation, and PLINK 1.9 and PRS-CS (cloned into PRScs/, requires h5py) for the PRS steps.

Example:
```
python3 Modeling/nested_cv.py
python3 Modeling/nongenetic_exclude_selfreport.py
python3 PRS/prep_prscs_inputs.py && bash PRS/run_prscs.sh 4
python3 PRS/prep_scoring_inputs.py && bash PRS/score_prs.sh
python3 PRS/prs_models.py 4
python3 PRS/prs14_models.py 4
python3 PRS/prs_permutation.py 4
```

The number after the scripts is the number of parallel jobs.
