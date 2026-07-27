# Input workbook data dictionary

The analysis reads `input_excel.xlsx` from the repository root. The workbook
must have the sheets `raw_fast`, `raw_hac`, and `raw_sup`. Each sheet represents
the same samples processed with one basecalling mode and must use two header
rows.

After loading, the two header components are joined with `_`. For example, a
top-level `Metadata` header and a second-level `SampleID` header become
`Metadata_SampleID`.

## Required flattened columns

| Column | Meaning or unit |
| --- | --- |
| `Metadata_SampleID` | Stable sample identifier shared across all three sheets |
| `Metadata_Tissue type` | Tissue description; values containing CSF or liquor are grouped as CSF |
| `Metadata_Age at Surgery/\nCSF puncture` | Age in years |
| `Metadata_Sex` | Recorded sex |
| `Metadata_A260/A280 \nbefore Library` | A260/A280 purity ratio before library preparation |
| `Metadata_A260/230 \nbefore Library` | A260/A230 purity ratio before library preparation |
| `Metadata_Nanodrop before library (ng/µL)` | DNA concentration in ng/µL |
| `Metadata_Input Amount DNA ng` | Total DNA input in ng |
| `Metadata_Reads generated` | Number of generated reads |
| `Metadata_Estimated Bases` | Number of estimated bases |
| `Metadata_Estimated N50` | Read N50 in bases |
| `Metadata_Tumor fraction (%)` | Estimated tumor fraction in percent |
| `Metadata_Ploidy` | Estimated ploidy |
| `Metadata_Sequencing Coverage \nafter QC` | Sequencing coverage after QC |
| `Metadata_CpG Sites` | Number of CpG sites |
| `nanoDx_Confidence Score Level` | nanoDx score |
| `nanoDx_Runtime nanodx` | nanoDx runtime in minutes |
| `nanoDx_Methylation Class Level` | nanoDx class label |
| `Sturgeon_Sturgeon Confidence Score Level` | Sturgeon score |
| `Sturgeon_Runtime Sturgeon` | Sturgeon runtime in minutes |
| `Sturgeon_Sturgeon Methylation Class Level` | Sturgeon class label |
| `MethyLYZR_MethyLYZR Confidence Score Level` | MethyLYZR score |
| `MethyLYZR_Runtime Methylyzr` | MethyLYZR runtime in minutes |
| `MethyLYZR_MethylYZR Methylation Class Level` | MethyLYZR class label |
| `MethyLYZR_Histological Diagnosis` | Histological diagnosis used for broad-family comparison |

At least one of these alternative nanoDx Pod5 runtime columns must also be
present:

- `nanoDx_Runtime nanodx (Pod5)`
- `nanoDx_Runtime nanoDx (Pod5)`

The embedded line breaks shown as `\n` are significant because they are present
in the source headers. `run_analysis.py` reports every missing sheet or column
before analysis starts.

## Values and missing data

- Decimal commas and decimal points are accepted in numeric fields.
- The strings `n.a`, `n.a.`, `N/A`, `nan`, and an empty cell are treated as
  missing where numeric cleaning is applied.
- Sample identifiers must match across basecalling sheets.
- Scores are classified at nanoDx ≥ 0.2, Sturgeon ≥ 0.8, and MethyLYZR ≥ 0.6.
- Reads, bases, and N50 must be positive for technical QC to be assessable.

Before sharing a workbook, remove direct identifiers and review free-text
diagnosis and tissue fields for potentially identifying information.
