# alz-geo-pipeline

AD / MCI / control classification from blood expression data (GEO GSE63061) with XGBoost and SHAP.

## Run

```
pip install -r requirements.txt
python pipeline.py GSE63061
```

The series matrix is downloaded from GEO into `data/`. Outputs are written to `output/`.

`run_in_colab.ipynb` runs the same steps in Google Colab.
