# Preparing tabular data | Two datasets, two scales

**What goes wrong if we standardise everything first?** A scaled age loses its unit. Averaging a centred survival label can even make the survival rate look close to zero. This exercise keeps descriptive statistics in their original units and prepares separate numerical matrices for modelling.

[Analysis code](preprocess.py) · [Example output](example_summary.json) · [Tests](test_preprocess.py)

## What the files contain

| Bundled data | Rows | Training / validation | Output columns | Mean observed age |
| --- | ---: | ---: | ---: | ---: |
| [Titanic](titanic.csv) | 891 | 712 / 179 | 10 | 29.70 years |
| [Credit applications](application_train.csv) | 29,999 | 23,999 / 6,000 | 242 | 43.91 years |

Age is available for 714 passengers. **342 of 891 survived (38.38%)**. For applications, age is estimated from negative days since birth. The value 365243 appears in 5,423 employment records. Treating it as a real duration produces an implausible thousand-year interval, so the code marks it missing and adds an indicator.

## How the transformation works

1. Set aside the outcome and remove identifiers. Drop passenger names, tickets and cabin codes to keep the example focused on transferable features.
2. Make a stratified 80/20 split with seed 42. Fit median imputation, standardisation, categorical imputation and one-hot encoding **only on training rows**. An unseen category maps to zeros in its block.
3. Check that the two matrices have the same width and contain finite values. Explore unusual records with Local Outlier Factor on at most 2,000 training rows. Flags affect the comparison plot only. All observations remain available.
4. Inspect the leading singular values and the strongest distinct numeric correlations. Compare recorded sex and survival in the full passenger table with a chi-square test. This describes an association within that dataset.

## Run locally

Use Python 3.12 in a fresh environment. Both CSV files are already present. No database or external data download is required.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python preprocess.py
```

Open `reports/summary.json` and the two PNG plots under `reports/`. Each plot shows observed ages, the training sample and the same sample after excluding flagged observations for comparison. The fitted normal curve is a visual reference. Use `--no-plots` for a text-only run or `--output PATH` to change the report directory.

The [original command](Data_Preprocessing_and_feature_engineering-Phase_1.py) runs the same analysis. The [tests](test_preprocess.py) cover target exclusion, sentinel handling, unseen categories and raw-scale summaries. Exact outlier counts may vary by library version.

[Automated checks](.github/workflows/prepare.yml) also run the complete analysis, compare the main counts and age summaries with the saved example, and verify that both plots are created.
