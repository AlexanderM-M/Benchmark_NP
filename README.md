# Nanopore methylation classification of CNS tissue and lumbar CSF

Analysis code for the matched 90-minute comparison of nanoDx, Sturgeon and MethyLYZR across FAST, HAC and SUP. Tissue family agreement uses independent integrated diagnoses. CSF results describe prediction composition.

## Reproduce the figures

Use Python 3.12 or 3.13 and the aggregate supplementary workbook from the article. The commands below expect a new output directory.

```bash
python -m pip install -r requirements.txt
python figures.py Supplementary_tables.xlsx figures
```

This writes figures 1–6 and S1 in EPS and PNG. The script uses Arial when installed and falls back to DejaVu Sans.

## Recompute the tables

Access to individual sequencing data and coded specimen results is restricted and available only upon request to the corresponding author, subject to institutional approval, participant consent and applicable data protection requirements. The repository contains code only.

With the approved coded analysis inputs in a separate directory, run

```bash
python analysis.py /path/to/inputs tables.xlsx
python figures.py tables.xlsx figures_recomputed
```

The analysis starts from classifier exports and technical summaries after selection of reads starting in the first 5,400 seconds. It computes the numerical contents of Tables S1–S24. Basecalling and classifier inference are upstream steps.

| Input CSV | Contents |
| --- | --- |
| predictions.csv | Top class ID, exact label, unrounded score, processing and feature metrics by specimen, mode and classifier |
| acquisition.csv | Read counts, retention, boundary crossings and model provenance per specimen and mode |
| reference.csv | One reference family per specimen, blank for unresolved tissue and all CSF |
| mapping.csv | Exact classifier, diagnostic level, identifier and label to family mapping |
| measurements.csv | Paired overlap and methylation agreement statistics per specimen and workflow |
| filters.csv | Retained measurements and MethyLYZR outputs at six filter settings, read length and recorded CSF fraction |

All specimen files use the same coded `sample_id`. Missing historical tumor fractions remain missing. The analysis validates the complete study grid and rejects unmapped class labels.

Run the synthetic checks with `python -m unittest discover -s tests -v`.
