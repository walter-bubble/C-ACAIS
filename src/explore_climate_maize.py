from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so charts save cleanly without blocking
import matplotlib.pyplot as plt
import pandas as pd

# Project root: c-acais-ai/
BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = PROCESSED_DIR / "figures"

DATA_FILE = PROCESSED_DIR / "climate_maize_2012_2020.csv"
CORR_OUTPUT_FILE = PROCESSED_DIR / "yield_correlations_muranga.csv"

TARGET_COUNTY = "Murang'a"

NON_CLIMATE_COLS = {
    "year",
    "area_ha",
    "production_mt",
    "yield_mt_ha",
    "yield_above_county_median",
}


def run_exploratory_analysis(
    data_path: Path = DATA_FILE,
    county: str = TARGET_COUNTY,
    save_plots: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Analyze Murang'a maize yield trends, climate correlations, and save Chapter 4 figures."""
    if not data_path.exists():
        raise FileNotFoundError(f"Missing merged dataset: {data_path}")

    df = pd.read_csv(data_path)
    df["county"] = df["county"].astype(str).str.strip()
    df = df[df["county"].str.lower() == county.lower()].sort_values("year").reset_index(drop=True)

    if df.empty:
        raise ValueError(f"No records found for county='{county}' in {data_path}")

    # Compute correlations between climate/soil features and maize yield
    numeric_df = df.select_dtypes(include="number")
    climate_cols = [c for c in numeric_df.columns if c not in NON_CLIMATE_COLS]

    correlations = (
        numeric_df[climate_cols + ["yield_mt_ha"]]
        .corr()["yield_mt_ha"]
        .drop("yield_mt_ha")
        .dropna()
    )
    correlations_ranked = correlations.reindex(
        correlations.abs().sort_values(ascending=False).index
    )

    if save_plots:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        _save_all_figures(df, FIGURES_DIR)

    return df, correlations_ranked


def _save_all_figures(df: pd.DataFrame, out_dir: Path) -> None:
    """Generate and save clean, thesis-ready exploratory figures for Murang'a County."""
    # 1. Maize Yield Trend (2012-2020)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df["year"], df["yield_mt_ha"], marker="o", linewidth=2, color="#1b5e20")
    for _, row in df.iterrows():
        ax.annotate(
            f"{row['yield_mt_ha']:.2f}",
            (row["year"], row["yield_mt_ha"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    ax.set_title("Murang'a County Maize Yield Trend (2012–2020)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Maize Yield (MT/HA)")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_muranga_yield_trend.png", dpi=300)
    plt.close(fig)

    # 2. Annual Rainfall vs. Maize Yield
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["pr_annual"], df["yield_mt_ha"], color="#0277bd", s=65)
    for _, row in df.iterrows():
        ax.annotate(str(int(row["year"])), (row["pr_annual"], row["yield_mt_ha"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_title("Annual Rainfall vs. Maize Yield — Murang'a County")
    ax.set_xlabel("Annual Rainfall (mm)")
    ax.set_ylabel("Maize Yield (MT/HA)")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_annual_rainfall_vs_yield.png", dpi=300)
    plt.close(fig)

    # 3. Seasonal Rainfall (Long Rains vs. Short Rains) vs. Maize Yield
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["long_rains"], df["yield_mt_ha"], color="#2e7d32", s=65, label="Long Rains (MAM)")
    if "short_rains" in df.columns:
        ax.scatter(df["short_rains"], df["yield_mt_ha"], color="#ef6c00", s=65, marker="s", label="Short Rains (OND)")
    ax.set_title("Seasonal Rainfall vs. Maize Yield — Murang'a County")
    ax.set_xlabel("Seasonal Rainfall Total (mm)")
    ax.set_ylabel("Maize Yield (MT/HA)")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_seasonal_rainfall_vs_yield.png", dpi=300)
    plt.close(fig)

    # 4. Consecutive Dry Days (CDD) vs. Maize Yield
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["cdd_annual"], df["yield_mt_ha"], color="#c62828", s=65)
    for _, row in df.iterrows():
        ax.annotate(str(int(row["year"])), (row["cdd_annual"], row["yield_mt_ha"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.set_title("Maximum Consecutive Dry Days (CDD) vs. Maize Yield — Murang'a County")
    ax.set_xlabel("Maximum Consecutive Dry Days (Days)")
    ax.set_ylabel("Maize Yield (MT/HA)")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_cdd_vs_yield.png", dpi=300)
    plt.close(fig)


def main():
    df, correlations = run_exploratory_analysis()

    CORR_OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    correlations.rename("pearson_r").to_csv(CORR_OUTPUT_FILE, header=True)

    print("=" * 65)
    print(f"EXPLORATORY CLIMATE–MAIZE ANALYSIS: {TARGET_COUNTY.upper()} COUNTY")
    print("=" * 65)
    print(f"Years analyzed: {len(df)} ({df['year'].min()}–{df['year'].max()})")
    print(
        f"Yield Summary (MT/HA): Mean={df['yield_mt_ha'].mean():.3f}, "
        f"Min={df['yield_mt_ha'].min():.3f}, Max={df['yield_mt_ha'].max():.3f}"
    )

    print("\nMaize Yield by Year:")
    print(df[["year", "area_ha", "production_mt", "yield_mt_ha"]].to_string(index=False))

    print("\nClimate Feature Correlations with Maize Yield (Ranked by |r|):")
    print(correlations.round(4).to_string())

    print(f"\nSaved correlations to: {CORR_OUTPUT_FILE}")
    print(f"Saved 4 figures to:    {FIGURES_DIR}")


if __name__ == "__main__":
    main()
