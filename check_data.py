"""Check whether the heart risk data behaves like real patient data.

Usage: python check_data.py
Prints the checks and writes images/data_check.png.
"""
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = "data/heart_disease_risk.csv"
TARGET = "Heart_Risk"
LOW, HIGH = "#64748b", "#c2410c"


def largest_correlation(df):
    corr = df.corr().to_numpy(copy=True)
    np.fill_diagonal(corr, 0)
    return np.abs(corr).max()


def main():
    raw = pd.read_csv(DATA)
    df = raw.drop_duplicates()
    factors = [c for c in df.columns if c not in ("Age", "Gender", TARGET)]
    low, high = df[df[TARGET] == 0], df[df[TARGET] == 1]

    print("Rows per class:", raw[TARGET].value_counts().to_dict())
    print("Duplicate rows:", len(raw) - len(df))
    share = pd.DataFrame({"Low risk": low[factors].mean(), "High risk": high[factors].mean()})
    print("\nShare of rows with each factor:")
    print(share.round(3).to_string())
    print(f"\nLargest correlation between two factors, low risk:  {largest_correlation(low[factors]):.3f}")
    print(f"Largest correlation between two factors, high risk: {largest_correlation(high[factors]):.3f}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    rows = np.arange(len(factors))
    left.hlines(rows, share["Low risk"], share["High risk"], color="#cbd5e1", linewidth=3)
    left.scatter(share["Low risk"], rows, color=LOW, label="Low risk", zorder=3)
    left.scatter(share["High risk"], rows, color=HIGH, label="High risk", zorder=3)
    left.set_yticks(rows, [f.replace("_", " ") for f in factors])
    left.invert_yaxis()
    left.set_xlim(0, 1)
    left.xaxis.set_major_formatter("{x:.0%}")
    left.set_title("The factors fall into two near-identical groups")
    left.set_xlabel("Share of rows with the factor")

    bins = np.arange(len(factors) + 2) - 0.5
    for group, color, name in [(low, LOW, "Low risk"), (high, HIGH, "High risk")]:
        right.hist(group[factors].sum(axis=1), bins=bins, color=color, alpha=0.75, label=name)
    right.axvline(7.5, color="#111111", linestyle="--", linewidth=1)
    right.set_title("Counting factors nearly separates the classes")
    right.set_xlabel("Number of risk factors present (dashed line: 8 or more)")
    right.set_ylabel("Rows")
    right.set_xticks(range(0, 17, 2))
    right.set_ylim(top=9500)
    right.legend(frameon=False, loc="upper center", ncols=2)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("images/data_check.png", dpi=150)


if __name__ == "__main__":
    main()
