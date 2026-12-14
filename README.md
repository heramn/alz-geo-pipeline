# alz-geo-pipeline

[![tests](https://github.com/heramn/alz-geo-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/heramn/alz-geo-pipeline/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25173410.svg)](https://doi.org/10.5281/zenodo.25173410)

Analysis code and results for:

> Heram Nagabhairu. *Probes Discarded by Detection Filtering Retain Cross-Cohort
> Classification Signal for Alzheimer's Disease in Two AddNeuroMed Blood
> Microarray Cohorts.* Manuscript.

## Main results

Cross-cohort AUROC, training on one cohort and testing on the other (seed 42,
DCR samples excluded, 95% bootstrap intervals):

| probe set | GSE63060 -> GSE63061 | GSE63061 -> GSE63060 |
|---|---|---|
| Dim (below the floor in every training sample) | 0.758 (0.683-0.824) | 0.723 (0.660-0.787) |
| Bright (training mean above the floor) | 0.886 | 0.864 |
| All 25,549 shared probes | 0.900 | 0.877 |
| Age and sex only | 0.621 | 0.643 |

- Permutation null for dim probes (1,000 label shuffles, refit end to end):
  mean 0.497 and 0.498, maximum 0.672 and 0.636, p = 0.001 in both directions.
- Age and sex regressed out of every probe: dim AUROC 0.737 and 0.657.
- Age-matched pairs: 0.752 and 0.691.
- Whole BeadChips held out (5-fold): dim 0.776 and 0.712.
- Leave-one-centre-out: dim 0.687 and 0.689.

## Installation

Python 3.13, pinned versions in `requirements.txt`.

```bash
git clone https://github.com/heramn/alz-geo-pipeline.git
cd alz-geo-pipeline
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Two AddNeuroMed whole-blood series from GEO, both public:

| series | chip | AD | CTL | used in the paper |
|---|---|---|---|---|
| GSE63060 | Illumina HT-12 v3 (GPL6947) | 145 | 104 | 249 |
| GSE63061 | Illumina HT-12 v4 (GPL10558) | 103 | 79 | 182 |

Shared probes: 25,549. `--exclude-dcr` drops the Dementia Case Registry
samples from GSE63061.

```bash
mkdir -p data
for g in GSE63060 GSE63061; do
  curl -L -o data/${g}_series_matrix.txt.gz \
    https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/$g/matrix/${g}_series_matrix.txt.gz
done
```

## Reproducing the results

```bash
python analysis.py --stages fast --exclude-dcr                 # A1-A5, A7, A8, R1-R3
python analysis.py --stages T1   --exclude-dcr --perm-jobs 4   # permutation null
python analysis.py --stages A6   --exclude-dcr                 # hyperparameter grid (optional)
python build_report.py results_anm.json                        # output/results_anm_report.html

python checks/confounds.py         # age, sex and BeadChip checks (C1-C6)
python checks/xcohort_robust.py    # cross-cohort model family and floor sweep
```

Outputs go to `output/`. T1 resumes from its last checkpoint.

Options: `--nthread N`, `--perm-jobs N`, `--nperm N`, `--device cuda`,
`--out NAME`.

`colab_run.ipynb` runs the same steps on Google Colab.

## Tests

```bash
pip install pytest
pytest -q tests
```

No GEO download needed.

## Results files

| file | produced by |
|---|---|
| `results/results_anm.json` | `analysis.py`, every stage, DCR excluded |
| `results/confounds.json` | `checks/confounds.py` |
| `results/xcohort_robust.json` | `checks/xcohort_robust.py` |

## Settings

- Floor: KDE peak of per-probe training means + 3 x SD of means near the peak.
- Dim (`STRICT-100`): at or below the floor in every training sample.
  Bright (`DETECTED`): training mean above the floor. `ALL`: no filter.
- Within-sample rank transform, `SelectKBest(f_classif, k=500)`, XGBoost
  (300 trees, depth 4, learning rate 0.05, subsample 0.8, colsample 0.8, seed 42).

## Stages

| key | stage |
|---|---|
| A1 | cross-cohort AUROC, 2000-resample bootstrap CIs |
| A2 | within-cohort 5-fold CV |
| A3 | age+sex baseline |
| A4 | case-control study flag |
| A5 | XGBoost, L2 logistic, random forest |
| A6 | nested hyperparameter grid |
| A7 | BeadChip and centre prediction |
| A8 | leave-one-centre-out |
| R1 | model seeds 0-9 |
| R2 | floor sweep, `FLOOR_K` 2.0-4.0 |
| R3 | KDE bandwidth and subsample seed |
| T1 | permutation null, 1,000 shuffles |
| C1-C6 | `checks/confounds.py`: age+sex baseline, residualized ranks, LR test, age-matched pairs, chip balance, chips held out |

## Repository layout

```
analysis.py        full pipeline (all stages)
build_report.py    results JSON -> self-contained HTML report
checks/            confound and cross-cohort robustness checks
tests/             fast tests (no data download needed)
results/           results files behind the manuscript
colab_run.ipynb    Google Colab runner
legacy/            earlier single-cohort script
data/              GEO series matrices (downloaded, not tracked)
output/            local run output (not tracked)
```

## Citation

See `CITATION.cff`.

## License

MIT. See `LICENSE`.
