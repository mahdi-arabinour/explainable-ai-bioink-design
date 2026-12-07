# Canonical analysis order

Run `python run_full_analysis.py` from the repository root. The runner checks required inputs, regenerates outputs, and verifies numerical results. `--preflight-only` checks prerequisites; `--dry-run` lists the execution order.

1. `src/prepare_canonical_inputs.py`: prepare canonical inputs.
2. `src/generate_descriptive_figures.py`: descriptive figures and manuscript heatmaps.
3. `src/simple_baselines.py`: simple baselines.
4. `src/dimensionless_stress_ratio.py`: dimensionless stress ratio.
5. `src/nested_cross_validation.py`: nested validation.
6. `src/r2_aggregation.py`: R2 aggregation.
7. `src/baseline_contrast.py`: baseline vs nested.
8. `src/lofo_uncertainty.py`: LOFO uncertainty.
9. `src/feature_attribution.py`: XAI.
10. `src/representation_sensitivity.py`: representation sensitivity.
11. `src/table_reconciliation.py`: Table2-S19 reconciliation.
12. `src/table_reconciliation_audit.py`: reconciliation audit.
13. `src/measured_candidate_set.py`: candidate set.
14. `src/pr_threshold_sensitivity.py`: Pr threshold sensitivity.
15. `src/retrospective_ranking_bootstrap.py`: retrospective ranking bootstrap.
16. `src/finalize_analysis_assets.py`: final scientific assets.

After the core steps, the runner consolidates supporting tables and figures, executes `src/xai_audit.py` and `src/oof_permutation_audit.py`, and checks numerical results. The optional source audit uses `src/audit_source_data.py`.
