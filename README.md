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
- Also downlaod the `idmap.xlsx` file at this [link](https://github.com/carpenter-singh-lab/2022_Haghighi_NatureMethods/blob/main/idmap.xlsx) to convert L1000 probae names to gene names in `curate_data.ipynb`

**Workflow:**
- Download data using the steps above
- Run `curate_data.ipynb` for initial data and metadata curation
- Run `LINCS_proc_data.ipynb` to further process LINCS data
- Run `BRAY_proc_data.ipynb` to further process BRAY data
