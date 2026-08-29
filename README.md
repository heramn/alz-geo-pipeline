# alz-geo-pipeline

Cross-cohort analysis of probes removed by detection filtering in the AddNeuroMed blood expression series GSE63060 and GSE63061.

## Data

GEO series matrices for GSE63060 and GSE63061, placed in `data/` (not tracked).

## Run

```
pip install -r requirements.txt
python analysis.py --stages fast   # A1-A5, A7, A8, R1-R3
python analysis.py --stages T1     # permutation null (checkpointed)
python analysis.py --stages A6     # hyperparameter grid
python build_report.py
```

Results are written to `output/results.json`; `build_report.py` writes an HTML report next to it.

`colab_run.ipynb` runs the stages in Google Colab.

`pipeline.py` and `run_in_colab.ipynb` are the earlier single-cohort (GSE63061) version.
