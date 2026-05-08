# mito-paint
**Data References:**
- Data Source Paper: [link](https://www.nature.com/articles/s41592-022-01667-0)
- Data Source Git: [link](https://github.com/carpenter-singh-lab/2022_Haghighi_NatureMethods)

**Data Download:**
- Install the AWS CLI: [link](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
- Run the command below in the CLI:
```
aws s3 sync \
  --no-sign-request \
  s3://cellpainting-gallery/cpg0003-rosetta/broad/workspace/preprocessed_data .
```
- Also download the `idmap.xlsx` file at this [link](https://github.com/carpenter-singh-lab/2022_Haghighi_NatureMethods/blob/main/idmap.xlsx) to convert L1000 probe names to gene names in `curate_data.ipynb`

**Workflow:**
- Download data using the steps above
- Run `curate_data.ipynb` for initial data and metadata curation
- Run `LINCS_proc_data.ipynb` to further process LINCS data
- Run `BRAY_proc_data.ipynb` to further process BRAY data
- Run scripts for classification and regression as described below

**Classification Scripts:**
- All models are stored in `classification_models.py` for predicting mitochondrial fragmentation class using L1000 data and L1000 + Morgan Fingerprint data
- Run `LINCS_mito_classification.ipynb` and `BRAY_mito_classification.ipynb` for classification on perturbation id and dosage pair aggregated records for LINCS and BRAY respectively
- Run `GEN_mito_classification.ipynb` for external validation in BRAY of classification models trained on LINCS for perturbation id and dosage pair aggregated records
- Run `FULL_mito_classification.ipynb` for classification on perturbation id and dosage pair records across replicates in LINCS

**Regression Scripts:**
- All models are stored in `regression_models.py` for predicting mitochondrial granularity 1 and granularity 16 values using L1000 data and L1000 + Morgan Fingerprint data
- Run `LINCS_{gran1 or gran16}_regression.ipynb` and `BRAY_{gran1 or gran16}_regression.ipynb` for regression on perturbation id and dosage pair aggregated records for LINCS and BRAY respectively
- Run `GEN_{gran1 or gran16}_regression.ipynb` for external validation in BRAY of regression models trained on LINCS for perturbation id and dosage pair aggregated records
- Run `FULL_{gran1 or gran16}_regression.ipynb` for regression on perturbation id and dosage pair records across replicates in LINCS

