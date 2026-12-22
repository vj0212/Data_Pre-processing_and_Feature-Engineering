"""Fit reusable transformations and describe both bundled tables."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, norm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATASETS = {
    "titanic": ("titanic.csv", "Survived", ["PassengerId", "Name", "Ticket", "Cabin"], "Age"),
    "applications": ("application_train.csv", "TARGET", ["SK_ID_CURR"], "DAYS_BIRTH"),
}


def features(df, name):
    _, target, exclude, _ = DATASETS[name]
    x = df.drop(columns=[target, *exclude]).copy()
    if name == "applications":
        # A positive interval of about 1,000 years cannot represent tenure.
        unknown = x["DAYS_EMPLOYED"].eq(365243)
        x["employment_days_unknown"] = unknown.astype(int)
        x.loc[unknown, "DAYS_EMPLOYED"] = np.nan
        x["age_years"] = -x.pop("DAYS_BIRTH") / 365.25
    return x, df[target]


def build_transformer(x):
    numeric = x.select_dtypes(include="number").columns.tolist()
    categorical = x.columns.difference(numeric).tolist()
    return ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                                  StandardScaler()), numeric),
        ("categories", make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                                     OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])


def analyze(df, name):
    x, y = features(df, name)
    train, valid = train_test_split(x, test_size=.2, stratify=y, random_state=42)
    prep = build_transformer(train)
    a = prep.fit_transform(train)
    b = prep.transform(valid)
    if a.shape[1] != b.shape[1] or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Expected aligned, finite matrices")
    # Bound the pairwise neighbour search and SVD for a laptop.
    sample = a[np.random.default_rng(42).permutation(len(a))[:2000]]
    flags = LocalOutlierFactor(n_neighbors=20).fit_predict(sample)
    numeric_columns = prep.transformers_[0][2]
    z = pd.DataFrame(sample[:, :len(numeric_columns)], columns=numeric_columns)
    corr = z.corr()
    pairs = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    pairs = pairs.loc[pairs.abs().nlargest(5).index]
    years = x["Age" if name == "titanic" else "age_years"].dropna()
    result = {
        "rows": len(df), "train": len(a), "validation": len(b), "features": a.shape[1],
        "age_observations": len(years), "mean_age_years": round(float(years.mean()), 3),
        "diagnostic_sample": len(sample), "lof_flags": int((flags == -1).sum()),
        "first_singular_values": np.linalg.svd(sample, compute_uv=False)[:5].round(3).tolist(),
        "numeric_correlations": [[u, v, round(float(r), 4)] for (u, v), r in pairs.items()],
    }
    if name == "applications":
        result["employment_days_unknown"] = int(x["employment_days_unknown"].sum())
    if name == "titanic":
        chi, p, dof, _ = chi2_contingency(pd.crosstab(df["Sex"], y))
        result.update(survival_fraction=float(y.mean()), chi_square=float(chi),
                      p_value=float(p), degrees_of_freedom=int(dof))
    return result, years, z, flags


def plot(name, years, z, flags, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
    ax = axes[0]
    ax.hist(years, bins=25, density=True, color="#16796d", alpha=.8)
    grid = np.linspace(years.min(), years.max(), 160)
    ax.plot(grid, norm.pdf(grid, *norm.fit(years)), color="#ad5220", label="Fitted normal density")
    ax.set(xlabel="Age in years", ylabel="Density", title="Observed ages")
    ax.legend(frameon=False)
    for panel, frame, title in [(axes[1], z, "Training sample"),
                                 (axes[2], z.loc[flags == 1], "Without flagged rows")]:
        frame.iloc[:, :5].boxplot(ax=panel, rot=40, grid=False, fontsize=8)
        panel.set(title=title, ylabel="Standard deviations")
    fig.savefig(out / f"{name}.png", dpi=135)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    results = {}
    for name, (filename, *_) in DATASETS.items():
        results[name], years, z, flags = analyze(pd.read_csv(args.data_dir / filename), name)
        if not args.no_plots:
            plot(name, years, z, flags, args.output)
    payload = json.dumps(results, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
