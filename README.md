# Explainable AI-Guided Assessment of Printability in Acellular Alginate–Hyaluronic Acid Inks: A Validation-Focused Reanalysis

**Mahdi Arabinour, Nargis Sultani, Xiangyang Zhou, and Lobat Tayebi**

This computational package (v1.0.2) accompanies a secondary reanalysis of published acellular alginate–hyaluronic acid ink data. No new experimental measurements were generated. The modeled outputs are printability ratio (Pr), spreading ratio (SR), mass flow rate (Qm), and angular fidelity (AF).

## Contents

- `data/processed/`: curated source Tables S1–S3, processed features and target-specific datasets.
- `data/source/`: source citation and provenance method.
- `src/`: preparation, modeling, validation, interpretation, screening, and verification scripts.
- `notebooks/00_master_analysis.ipynb`: executable analysis notebook.
- `results/`: detailed numerical results, predictions, diagnostics, and figures.
- `supplementary/analysis_outputs/`: consolidated supporting tables and figures.
- `supplementary/tables/` and `supplementary/figures/`: additional source-derived and descriptive materials. Use the table register for authoritative file selection.
- `archive/retrospective_candidate_input/`: the fixed 17-condition list required for the retrospective formulation-cluster bootstrap; not the final candidate set.
- `docs/SUPPLEMENTARY_TABLE_REGISTER.md`: mapping to the accompanying Supporting Information.

## Run the analysis

Install the pinned dependencies in a new environment, then run from the repository root:

```bash
conda env create -f environment.yml
conda activate explainable-ai-bioink-design
python run_full_analysis.py --preflight-only
python run_full_analysis.py
```

Alternatively, open `notebooks/00_master_analysis.ipynb` in Jupyter from the repository root, restart the kernel, and run all cells. The command-line runner is the canonical end-to-end entry point. It regenerates the scientific outputs from the curated data and fixed retrospective input; it does not require the publisher PDF for the core analysis. For the optional source-table verification, obtain the publisher Supporting Information and run `python run_full_analysis.py --provenance-pdf /path/to/Perin_supporting_information.pdf`.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md), [RUN_ORDER.md](RUN_ORDER.md), [the table register](docs/SUPPLEMENTARY_TABLE_REGISTER.md), and [DATA_USE_NOTICE.md](DATA_USE_NOTICE.md). The software license is MIT; the source publication is CC BY 4.0 (DOI: 10.1021/acsbiomaterials.2c01143).
