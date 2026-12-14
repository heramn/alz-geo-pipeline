# legacy

Earlier single-cohort analysis. Not used for the manuscript results.

- `pipeline.py`: AD, MCI and CTL classification in GSE63061 (382 samples), top
  500 probes by ANOVA F-test plus age and sex, XGBoost, stratified 5-fold CV,
  SHAP. Accuracy 0.573, macro-F1 0.556, one-vs-rest AUC 0.738.
- `run_in_colab.ipynb`: Colab runner for `pipeline.py`.
- `requirements.txt`: versions for this script.

```bash
pip install -r legacy/requirements.txt
python legacy/pipeline.py GSE63061
```
