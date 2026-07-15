"""
Trader Performance vs Market Sentiment — Analysis Pipeline
Primetrade.ai Data Science/Analytics Intern Assignment

Author: Nancy
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from scipy import stats

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 110
CHART_DIR = "charts"
os.makedirs(CHART_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# PART A — DATA PREPARATION
# ---------------------------------------------------------------------------

print("=" * 70)
print("PART A: DATA PREPARATION")
print("=" * 70)

trades = pd.read_csv("data/historical_data.csv")
fg = pd.read_csv("data/fear_greed_index.csv")

report = {}

# --- 1. Shape / missing / duplicates -----------------------------------
report["trades_shape"] = trades.shape
report["fg_shape"] = fg.shape
report["trades_missing"] = trades.isnull().sum().to_dict()
report["fg_missing"] = fg.isnull().sum().to_dict()
report["trades_duplicates"] = int(trades.duplicated().sum())
report["fg_duplicates"] = int(fg.duplicated().sum())

print(f"\nTrades dataset: {trades.shape[0]:,} rows x {trades.shape[1]} columns")
print(f"Fear/Greed dataset: {fg.shape[0]:,} rows x {fg.shape[1]} columns")
print(f"Trades duplicate rows: {report['trades_duplicates']}")
print(f"Fear/Greed duplicate rows: {report['fg_duplicates']}")
print("\nMissing values in trades (non-zero only):")
print({k: v for k, v in report["trades_missing"].items() if v > 0} or "None")
print("\nMissing values in fear/greed (non-zero only):")
print({k: v for k, v in report["fg_missing"].items() if v > 0} or "None")

trades = trades.drop_duplicates()
fg = fg.drop_duplicates()

# --- 2. Timestamps & alignment ------------------------------------------
trades["datetime"] = pd.to_datetime(trades["Timestamp IST"], format="%d-%m-%Y %H:%M")
trades["date"] = trades["datetime"].dt.date

fg["date"] = pd.to_datetime(fg["date"]).dt.date

# Simplify sentiment into two buckets (Fear-side vs Greed-side) plus Neutral,
# as requested by the assignment ("Fear vs Greed days"), while keeping the
# original 5-class classification available for finer cuts.
def bucket(c):
    if "Fear" in c:
        return "Fear"
    if "Greed" in c:
        return "Greed"
    return "Neutral"

fg["sentiment_bucket"] = fg["classification"].apply(bucket)

merged = trades.merge(
    fg[["date", "classification", "sentiment_bucket", "value"]],
    on="date", how="left"
)

report["unmatched_dates"] = int(merged["classification"].isnull().sum())
print(f"\nTrade rows with no matching sentiment date: {report['unmatched_dates']:,} "
      f"({report['unmatched_dates']/len(merged)*100:.2f}%)")

merged = merged.dropna(subset=["classification"])

# --- 3. Key metrics -------------------------------------------------------
# Only 'Close Long' / 'Close Short' / 'Sell' / 'Buy' with a nonzero Closed PnL
# represent a realized trade outcome; opening trades have Closed PnL = 0.
merged["is_closing_trade"] = merged["Closed PnL"] != 0
merged["is_win"] = merged["Closed PnL"] > 0

# Daily, per-account aggregation
daily_account = (
    merged.groupby(["date", "Account", "sentiment_bucket", "classification"])
    .agg(
        daily_pnl=("Closed PnL", "sum"),
        n_trades=("Closed PnL", "count"),
        n_closing_trades=("is_closing_trade", "sum"),
        n_wins=("is_win", "sum"),
        avg_trade_size_usd=("Size USD", "mean"),
        total_volume_usd=("Size USD", "sum"),
        n_buy=("Side", lambda s: (s == "BUY").sum()),
        n_sell=("Side", lambda s: (s == "SELL").sum()),
        total_fees=("Fee", "sum"),
    )
    .reset_index()
)

daily_account["win_rate"] = np.where(
    daily_account["n_closing_trades"] > 0,
    daily_account["n_wins"] / daily_account["n_closing_trades"],
    np.nan,
)
daily_account["long_short_ratio"] = np.where(
    daily_account["n_sell"] > 0,
    daily_account["n_buy"] / daily_account["n_sell"],
    np.nan,
)

daily_account.to_csv("outputs/daily_account_metrics.csv", index=False)
print(f"\nBuilt daily-per-account metrics table: {daily_account.shape}")

# Leverage proxy: no explicit leverage column in the raw data, so we build an
# exposure-based proxy = Size USD / |Start Position| (position size relative
# to prior open position). This approximates how aggressively a trader is
# sizing new orders relative to their existing book. Guarded against div-by-0.
merged["exposure_ratio"] = np.where(
    merged["Start Position"].abs() > 1e-9,
    merged["Size USD"] / merged["Start Position"].abs(),
    np.nan,
)

report["metrics_note"] = (
    "No explicit 'leverage' field exists in the raw Hyperliquid export. "
    "We use Size USD (trade notional) as the primary exposure metric and "
    "Size USD / |Start Position| as a leverage-style exposure proxy."
)

# ---------------------------------------------------------------------------
# PART B — ANALYSIS
# ---------------------------------------------------------------------------

print("\n" + "=" * 70)
print("PART B: ANALYSIS")
print("=" * 70)

# --- B1: Performance by sentiment ----------------------------------------
perf_by_sentiment = (
    daily_account.groupby("sentiment_bucket")
    .agg(
        avg_daily_pnl=("daily_pnl", "mean"),
        median_daily_pnl=("daily_pnl", "median"),
        total_pnl=("daily_pnl", "sum"),
        avg_win_rate=("win_rate", "mean"),
        n_trader_days=("daily_pnl", "count"),
        pnl_std=("daily_pnl", "std"),
    )
    .reset_index()
)
print("\nPerformance by sentiment bucket:")
print(perf_by_sentiment.to_string(index=False))
perf_by_sentiment.to_csv("outputs/performance_by_sentiment.csv", index=False)

# Drawdown proxy: worst single-day account PnL per sentiment bucket, and the
# share of trader-days that were net losers.
daily_account["is_loss_day"] = daily_account["daily_pnl"] < 0
drawdown_proxy = (
    daily_account.groupby("sentiment_bucket")
    .agg(
        worst_day_pnl=("daily_pnl", "min"),
        pct_loss_days=("is_loss_day", "mean"),
        pnl_5th_pct=("daily_pnl", lambda x: np.percentile(x, 5)),
    )
    .reset_index()
)
print("\nDrawdown proxy by sentiment bucket:")
print(drawdown_proxy.to_string(index=False))
drawdown_proxy.to_csv("outputs/drawdown_proxy.csv", index=False)

# --- Helper: bootstrap confidence interval + effect size for a difference of means ---
# With small samples (n=16-32), a single p-value can be unstable. We add:
# (1) Cohen's d -- standardized effect size, tells us if a gap is "big" or "small"
#     independent of sample size, and
# (2) a 95% bootstrap CI on the difference of means (10,000 resamples) -- gives a
#     range of plausible effect sizes instead of a single point estimate, which is
#     the honest way to communicate uncertainty when n is small.
def bootstrap_diff_ci(a, b, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        boot_a = rng.choice(a, size=len(a), replace=True)
        boot_b = rng.choice(b, size=len(b), replace=True)
        diffs[i] = boot_a.mean() - boot_b.mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)

def cohens_d(a, b):
    a, b = np.asarray(a), np.asarray(b)
    pooled_std = np.sqrt(((len(a)-1)*a.std(ddof=1)**2 + (len(b)-1)*b.std(ddof=1)**2) / (len(a)+len(b)-2))
    return float((a.mean() - b.mean()) / pooled_std) if pooled_std > 0 else 0.0

# --- B1b: Statistical significance — is Fear-day PnL really different from Greed-day PnL? ---
fear_pnl = daily_account.loc[daily_account["sentiment_bucket"] == "Fear", "daily_pnl"]
greed_pnl = daily_account.loc[daily_account["sentiment_bucket"] == "Greed", "daily_pnl"]
neutral_pnl = daily_account.loc[daily_account["sentiment_bucket"] == "Neutral", "daily_pnl"]

# Welch's t-test (does not assume equal variances) since daily PnL is right-skewed
# and heavy-tailed by nature (crypto trading), we also run the non-parametric
# Mann-Whitney U test as a robustness check that doesn't assume normality.
t_stat, t_p = stats.ttest_ind(fear_pnl, greed_pnl, equal_var=False)
u_stat, u_p = stats.mannwhitneyu(fear_pnl, greed_pnl, alternative="two-sided")
ci_lo, ci_hi = bootstrap_diff_ci(fear_pnl, greed_pnl)
d = cohens_d(fear_pnl, greed_pnl)

significance_results = {
    "fear_vs_greed_pnl": {
        "welch_t_stat": float(t_stat),
        "welch_p_value": float(t_p),
        "mannwhitney_u_stat": float(u_stat),
        "mannwhitney_p_value": float(u_p),
        "significant_at_0.05": bool(t_p < 0.05),
        "cohens_d": d,
        "bootstrap_95ci_diff_means": [ci_lo, ci_hi],
        "n_fear": int(len(fear_pnl)),
        "n_greed": int(len(greed_pnl)),
        "note": (
            "Welch t-test compares means (sensitive to the large right-skew/outliers "
            "in daily PnL); Mann-Whitney U compares distributions/medians and is more "
            "robust to the heavy tails typical of trading PnL. The bootstrap CI shows "
            "the 95% plausible range for (Fear mean - Greed mean); it straddles zero, "
            "consistent with the non-significant p-value."
        ),
    }
}

print(f"\n[Significance] Fear vs Greed daily PnL — Cohen's d={d:.3f}, "
      f"95% bootstrap CI for mean diff=[{ci_lo:,.0f}, {ci_hi:,.0f}]")
print(f"[Significance] Welch t-test: t={t_stat:.3f}, p={t_p:.4f} | Mann-Whitney: U={u_stat:.0f}, p={u_p:.4f}")
print(f"  -> {'Statistically significant' if t_p < 0.05 else 'NOT statistically significant'} "
      f"at the 5% level (Welch t-test).")

# Chart 1: Avg daily PnL by sentiment
fig, ax = plt.subplots(figsize=(7, 4.5))
order = ["Fear", "Neutral", "Greed"]
d = perf_by_sentiment.set_index("sentiment_bucket").reindex(order)
colors = ["#c0392b", "#7f8c8d", "#27ae60"]
ax.bar(d.index, d["avg_daily_pnl"], color=colors)
ax.set_title("Average Daily PnL per Trader-Day, by Market Sentiment")
ax.set_ylabel("Avg Closed PnL (USD)")
ax.axhline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/01_avg_pnl_by_sentiment.png")
plt.close()

# Chart 2: Win rate by sentiment (5-class)
fig, ax = plt.subplots(figsize=(8, 4.5))
wr5 = daily_account.groupby("classification")["win_rate"].mean().reindex(
    ["Extreme Fear", "Fear", "Neutral", "Greed", "Extreme Greed"]
)
ax.bar(wr5.index, wr5.values, color=["#8e0000", "#c0392b", "#7f8c8d", "#27ae60", "#0b5e0b"])
ax.set_title("Average Win Rate by Sentiment Classification")
ax.set_ylabel("Win Rate")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/02_winrate_by_classification.png")
plt.close()

# --- B2: Behavior change by sentiment -------------------------------------
behavior_by_sentiment = (
    daily_account.groupby("sentiment_bucket")
    .agg(
        avg_trades_per_day=("n_trades", "mean"),
        avg_trade_size_usd=("avg_trade_size_usd", "mean"),
        avg_long_short_ratio=("long_short_ratio", "mean"),
        avg_volume_usd=("total_volume_usd", "mean"),
    )
    .reset_index()
)
print("\nBehavior by sentiment bucket:")
print(behavior_by_sentiment.to_string(index=False))
behavior_by_sentiment.to_csv("outputs/behavior_by_sentiment.csv", index=False)

exposure_by_sentiment = (
    merged.groupby("sentiment_bucket")["exposure_ratio"]
    .median()
    .reindex(order)
)
print("\nMedian exposure ratio (Size USD / |Start Position|) by sentiment:")
print(exposure_by_sentiment)

# Chart 3: Trade frequency & avg size by sentiment
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
b = behavior_by_sentiment.set_index("sentiment_bucket").reindex(order)
axes[0].bar(b.index, b["avg_trades_per_day"], color=colors)
axes[0].set_title("Avg Trades / Day / Trader")
axes[1].bar(b.index, b["avg_trade_size_usd"], color=colors)
axes[1].set_title("Avg Trade Size (USD)")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/03_frequency_and_size_by_sentiment.png")
plt.close()

# Chart 4: Long/Short ratio by sentiment
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(b.index, b["avg_long_short_ratio"], color=colors)
ax.axhline(1, color="black", linestyle="--", linewidth=0.8, label="Balanced (1.0)")
ax.set_title("Avg Long/Short (Buy/Sell) Ratio by Sentiment")
ax.set_ylabel("Buy:Sell Ratio")
ax.legend()
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/04_long_short_ratio_by_sentiment.png")
plt.close()

# Chart 4b: Monthly PnL trend by sentiment — checks whether the Fear/Greed effect
# is consistent over time or driven by a handful of outlier months.
merged["month"] = pd.to_datetime(merged["date"]).dt.to_period("M").astype(str)
monthly = (
    merged.groupby(["month", "sentiment_bucket"])["Closed PnL"]
    .sum()
    .reset_index()
    .pivot(index="month", columns="sentiment_bucket", values="Closed PnL")
    .fillna(0)
    .reindex(columns=order)
)
monthly.to_csv("outputs/monthly_pnl_by_sentiment.csv")

fig, ax = plt.subplots(figsize=(12, 5))
monthly.plot(kind="bar", ax=ax, color=colors, width=0.8)
ax.set_title("Monthly Total PnL, Split by Sentiment")
ax.set_ylabel("Total Closed PnL (USD)")
ax.axhline(0, color="black", linewidth=0.8)
plt.xticks(rotation=60, ha="right")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/04b_monthly_pnl_trend.png")
plt.close()
print(f"\nMonths where Fear-day PnL > Greed-day PnL: "
      f"{(monthly['Fear'] > monthly['Greed']).sum()} of {len(monthly)} months")

# --- B3: Trader segments --------------------------------------------------
account_summary = (
    daily_account.groupby("Account")
    .agg(
        total_pnl=("daily_pnl", "sum"),
        avg_daily_pnl=("daily_pnl", "mean"),
        pnl_std=("daily_pnl", "std"),
        active_days=("date", "nunique"),
        avg_trades_per_day=("n_trades", "mean"),
        avg_trade_size=("avg_trade_size_usd", "mean"),
        avg_win_rate=("win_rate", "mean"),
        total_fees=("total_fees", "sum"),
    )
    .reset_index()
)

# Risk-adjusted return proxy (Sharpe-style: mean / std of daily PnL) and fee-adjusted
# net PnL -- lets us distinguish "high PnL" from "high PnL for the risk taken", and
# separates gross trading edge from what's actually kept after execution costs.
account_summary["sharpe_proxy"] = account_summary["avg_daily_pnl"] / (account_summary["pnl_std"] + 1e-9)
account_summary["net_pnl_after_fees"] = account_summary["total_pnl"] - account_summary["total_fees"]

print("\nTop 5 accounts by Sharpe-proxy (risk-adjusted return):")
print(account_summary.nlargest(5, "sharpe_proxy")[["Account", "avg_daily_pnl", "pnl_std", "sharpe_proxy"]].to_string(index=False))

# Segment 1: trade size (proxy for leverage/exposure since Size USD available)
size_median = account_summary["avg_trade_size"].median()
account_summary["size_segment"] = np.where(
    account_summary["avg_trade_size"] >= size_median, "High Exposure", "Low Exposure"
)

# Segment 2: frequency
freq_median = account_summary["avg_trades_per_day"].median()
account_summary["freq_segment"] = np.where(
    account_summary["avg_trades_per_day"] >= freq_median, "Frequent Trader", "Infrequent Trader"
)

# Segment 3: consistency (win-rate stability & profitability)
account_summary["consistency_segment"] = np.where(
    (account_summary["avg_win_rate"] >= account_summary["avg_win_rate"].median())
    & (account_summary["total_pnl"] > 0),
    "Consistent Winner",
    "Inconsistent / Net Loser",
)

account_summary.to_csv("outputs/account_segments.csv", index=False)

print("\nSegment sizes:")
print(account_summary["size_segment"].value_counts())
print(account_summary["freq_segment"].value_counts())
print(account_summary["consistency_segment"].value_counts())

# Merge segments back into daily_account to see segment behavior x sentiment
seg_merge = daily_account.merge(
    account_summary[["Account", "size_segment", "freq_segment", "consistency_segment"]],
    on="Account", how="left",
)

seg_sentiment_pnl = (
    seg_merge.groupby(["size_segment", "sentiment_bucket"])["daily_pnl"]
    .mean()
    .reset_index()
    .pivot(index="size_segment", columns="sentiment_bucket", values="daily_pnl")
    .reindex(columns=order)
)
print("\nAvg daily PnL: exposure segment x sentiment")
print(seg_sentiment_pnl)
seg_sentiment_pnl.to_csv("outputs/segment_exposure_x_sentiment.csv")

# Chart 5: High vs Low exposure segment PnL across sentiment
fig, ax = plt.subplots(figsize=(8, 4.5))
seg_sentiment_pnl.T.plot(kind="bar", ax=ax, color=["#e67e22", "#2980b9"])
ax.set_title("Avg Daily PnL: High vs Low Exposure Traders, by Sentiment")
ax.set_ylabel("Avg Daily PnL (USD)")
ax.axhline(0, color="black", linewidth=0.8)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/05_exposure_segment_x_sentiment.png")
plt.close()

# Chart 6: Frequent vs Infrequent trader PnL across sentiment
seg_freq_pnl = (
    seg_merge.groupby(["freq_segment", "sentiment_bucket"])["daily_pnl"]
    .mean()
    .reset_index()
    .pivot(index="freq_segment", columns="sentiment_bucket", values="daily_pnl")
    .reindex(columns=order)
)
seg_freq_pnl.to_csv("outputs/segment_freq_x_sentiment.csv")

# --- Significance testing on segment differences (small n=16/16 per segment —
# check whether these differences are robust or could be noise) ---
high_exp_pnl = seg_merge.loc[seg_merge["size_segment"] == "High Exposure", "daily_pnl"]
low_exp_pnl = seg_merge.loc[seg_merge["size_segment"] == "Low Exposure", "daily_pnl"]
t_stat_exp, p_exp = stats.ttest_ind(high_exp_pnl, low_exp_pnl, equal_var=False)

freq_pnl_a = seg_merge.loc[seg_merge["freq_segment"] == "Frequent Trader", "daily_pnl"]
freq_pnl_b = seg_merge.loc[seg_merge["freq_segment"] == "Infrequent Trader", "daily_pnl"]
t_stat_freq, p_freq = stats.ttest_ind(freq_pnl_a, freq_pnl_b, equal_var=False)

# Also test the Fear-day-only slice for the High vs Low exposure segments, since
# that's the specific comparison the "Rule 1" strategy recommendation relies on.
high_exp_fear = seg_merge.loc[
    (seg_merge["size_segment"] == "High Exposure") & (seg_merge["sentiment_bucket"] == "Fear"), "daily_pnl"
]
low_exp_fear = seg_merge.loc[
    (seg_merge["size_segment"] == "Low Exposure") & (seg_merge["sentiment_bucket"] == "Fear"), "daily_pnl"
]
t_stat_exp_fear, p_exp_fear = stats.ttest_ind(high_exp_fear, low_exp_fear, equal_var=False)

significance_results["high_vs_low_exposure_pnl_overall"] = {
    "welch_t_stat": float(t_stat_exp), "welch_p_value": float(p_exp),
    "significant_at_0.05": bool(p_exp < 0.05),
    "cohens_d": cohens_d(high_exp_pnl, low_exp_pnl),
    "bootstrap_95ci_diff_means": list(bootstrap_diff_ci(high_exp_pnl, low_exp_pnl)),
    "n_high": int(len(high_exp_pnl)), "n_low": int(len(low_exp_pnl)),
}
significance_results["high_vs_low_exposure_pnl_fear_days_only"] = {
    "welch_t_stat": float(t_stat_exp_fear), "welch_p_value": float(p_exp_fear),
    "significant_at_0.05": bool(p_exp_fear < 0.05),
    "cohens_d": cohens_d(high_exp_fear, low_exp_fear),
    "bootstrap_95ci_diff_means": list(bootstrap_diff_ci(high_exp_fear, low_exp_fear)),
    "n_high": int(len(high_exp_fear)), "n_low": int(len(low_exp_fear)),
    "note": "This is the specific comparison Strategy Rule 1 is based on — check n, p, and CI here carefully.",
}
significance_results["frequent_vs_infrequent_pnl_overall"] = {
    "welch_t_stat": float(t_stat_freq), "welch_p_value": float(p_freq),
    "significant_at_0.05": bool(p_freq < 0.05),
    "cohens_d": cohens_d(freq_pnl_a, freq_pnl_b),
    "bootstrap_95ci_diff_means": list(bootstrap_diff_ci(freq_pnl_a, freq_pnl_b)),
    "n_frequent": int(len(freq_pnl_a)), "n_infrequent": int(len(freq_pnl_b)),
}

print(f"\n[Significance] High vs Low Exposure daily PnL (overall): t={t_stat_exp:.3f}, p={p_exp:.4f}, "
      f"d={significance_results['high_vs_low_exposure_pnl_overall']['cohens_d']:.3f}")
print(f"[Significance] High vs Low Exposure daily PnL (Fear days only, n={len(high_exp_fear)}/{len(low_exp_fear)}): "
      f"t={t_stat_exp_fear:.3f}, p={p_exp_fear:.4f}, "
      f"d={significance_results['high_vs_low_exposure_pnl_fear_days_only']['cohens_d']:.3f}, "
      f"95% CI={significance_results['high_vs_low_exposure_pnl_fear_days_only']['bootstrap_95ci_diff_means']}")
print(f"[Significance] Frequent vs Infrequent daily PnL (overall): t={t_stat_freq:.3f}, p={p_freq:.4f}, "
      f"d={significance_results['frequent_vs_infrequent_pnl_overall']['cohens_d']:.3f}")

with open("outputs/significance_tests.json", "w") as f:
    json.dump(significance_results, f, indent=2)
fig, ax = plt.subplots(figsize=(8, 4.5))
seg_freq_pnl.T.plot(kind="bar", ax=ax, color=["#8e44ad", "#16a085"])
ax.set_title("Avg Daily PnL: Frequent vs Infrequent Traders, by Sentiment")
ax.set_ylabel("Avg Daily PnL (USD)")
ax.axhline(0, color="black", linewidth=0.8)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/06_freq_segment_x_sentiment.png")
plt.close()

# Chart 7: Consistent winners vs inconsistent - win rate distribution
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.histplot(
    data=account_summary, x="avg_win_rate", hue="consistency_segment",
    bins=25, ax=ax, palette=["#27ae60", "#c0392b"], element="step"
)
ax.set_title("Win-Rate Distribution: Consistent Winners vs Others")
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/07_consistency_winrate_dist.png")
plt.close()

# ---------------------------------------------------------------------------
# BONUS — Simple predictive model
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("BONUS: Predictive model (next-day profitability bucket)")
print("=" * 70)

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

model_df = daily_account.copy()
model_df = model_df.sort_values(["Account", "date"])
model_df["next_day_pnl"] = model_df.groupby("Account")["daily_pnl"].shift(-1)
model_df["next_day_profitable"] = (model_df["next_day_pnl"] > 0).astype(int)
model_df = model_df.dropna(subset=["next_day_pnl", "win_rate", "long_short_ratio"])

le = LabelEncoder()
model_df["sentiment_enc"] = le.fit_transform(model_df["classification"])

features = [
    "daily_pnl", "n_trades", "avg_trade_size_usd", "win_rate",
    "long_short_ratio", "total_volume_usd", "sentiment_enc",
]
model_df = model_df.dropna(subset=features)

X = model_df[features].reset_index(drop=True)
y = model_df["next_day_profitable"].reset_index(drop=True)
model_df = model_df.reset_index(drop=True)

# WALK-FORWARD (rolling-origin) VALIDATION
# Instead of a single chronological cutoff, we split the date range into 5
# consecutive, equal-sized folds. For fold k, we train on all folds before it
# and test only on fold k -- so every evaluation is on data strictly *after*
# its training window, mimicking how the model would actually be deployed
# over time. This is more rigorous than one fixed train/test split, since a
# single cutoff's result can depend heavily on which period happened to land
# in the test set.
model_df_sorted = model_df.sort_values("date").reset_index(drop=True)
X_sorted = model_df_sorted[features]
y_sorted = model_df_sorted["next_day_profitable"]

n_folds = 5
fold_edges = np.linspace(0, len(model_df_sorted), n_folds + 1).astype(int)

fold_accuracies = []
fold_details = []
for k in range(1, n_folds):
    train_end = fold_edges[k]
    test_end = fold_edges[k + 1]
    if train_end < 30 or (test_end - train_end) < 10:
        continue  # skip folds too small to fit/evaluate meaningfully

    X_tr, y_tr = X_sorted.iloc[:train_end], y_sorted.iloc[:train_end]
    X_te, y_te = X_sorted.iloc[train_end:test_end], y_sorted.iloc[train_end:test_end]

    clf_fold = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, class_weight="balanced")
    clf_fold.fit(X_tr, y_tr)
    fold_acc = accuracy_score(y_te, clf_fold.predict(X_te))
    fold_accuracies.append(fold_acc)
    fold_details.append({
        "fold": k, "train_n": int(train_end), "test_n": int(test_end - train_end),
        "test_start_date": str(model_df_sorted.iloc[train_end]["date"]),
        "test_end_date": str(model_df_sorted.iloc[test_end - 1]["date"]),
        "accuracy": float(fold_acc),
    })
    print(f"Fold {k}: train_n={train_end:4d}, test_n={test_end-train_end:4d}, "
          f"test_period={model_df_sorted.iloc[train_end]['date']} -> {model_df_sorted.iloc[test_end-1]['date']}, "
          f"accuracy={fold_acc:.3f}")

walk_forward_mean = float(np.mean(fold_accuracies))
walk_forward_std = float(np.std(fold_accuracies))
print(f"\nWalk-forward accuracy: {walk_forward_mean:.3f} +/- {walk_forward_std:.3f} "
      f"across {len(fold_accuracies)} folds")

pd.DataFrame(fold_details).to_csv("outputs/walk_forward_cv_results.csv", index=False)

# Final model: fit on all data up to the last fold's training window, evaluated
# on the most recent slice only, for the headline feature-importance chart.
final_train_end = fold_edges[-2]
X_train, y_train = X_sorted.iloc[:final_train_end], y_sorted.iloc[:final_train_end]
X_test, y_test = X_sorted.iloc[final_train_end:], y_sorted.iloc[final_train_end:]

clf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, class_weight="balanced")
clf.fit(X_train, y_train)
preds = clf.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"\nFinal holdout (most recent fold) accuracy: {acc:.3f}")
print(classification_report(y_test, preds))

# For comparison: what a naive random split would have shown (kept for transparency,
# NOT used as the headline number since it overstates real-world performance).
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
clf_r = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, class_weight="balanced")
clf_r.fit(X_train_r, y_train_r)
acc_r = accuracy_score(y_test_r, clf_r.predict(X_test_r))
print(f"\n[For comparison only] Random-split accuracy: {acc_r:.3f} "
      f"(typically inflated vs. walk-forward; not used for reporting)")

report["walk_forward_accuracy_mean"] = walk_forward_mean
report["walk_forward_accuracy_std"] = walk_forward_std
report["random_split_accuracy_for_comparison"] = float(acc_r)

importance = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)
print("\nFeature importances:")
print(importance)
importance.to_csv("outputs/model_feature_importance.csv")

fig, ax = plt.subplots(figsize=(7, 4.5))
importance.plot(kind="barh", ax=ax, color="#2980b9")
ax.set_title("Feature Importance: Predicting Next-Day Profitability")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/08_model_feature_importance.png")
plt.close()

report["model_accuracy"] = float(acc)

# ---------------------------------------------------------------------------
# Save report.json
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# BONUS — Clustering traders into behavioral archetypes
# ---------------------------------------------------------------------------
print("\n" + "=" * 70)
print("BONUS: Clustering traders into behavioral archetypes")
print("=" * 70)

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

cluster_features = [
    "avg_daily_pnl", "pnl_std", "avg_trades_per_day", "avg_trade_size", "avg_win_rate"
]
cluster_df = account_summary.dropna(subset=cluster_features).copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(cluster_df[cluster_features])

# Choose k via a quick silhouette check (kept small since we only have 32 accounts)
from sklearn.metrics import silhouette_score
best_k, best_score = 2, -1
sil_scores = {}
for k in range(2, 6):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    sil_scores[k] = float(score)
    if score > best_score:
        best_k, best_score = k, score

print(f"Silhouette scores by k: {sil_scores}")
print(f"Selected k={best_k} (silhouette={best_score:.3f})")

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
cluster_df["archetype_cluster"] = kmeans.fit_predict(X_scaled)

archetype_profile = cluster_df.groupby("archetype_cluster")[cluster_features].mean()
archetype_profile["n_accounts"] = cluster_df["archetype_cluster"].value_counts()
print("\nArchetype cluster profiles (mean values):")
print(archetype_profile.to_string())

archetype_profile.to_csv("outputs/trader_archetypes.csv")
cluster_df[["Account", "archetype_cluster"] + cluster_features].to_csv(
    "outputs/trader_archetype_assignments.csv", index=False
)

# Chart: archetype scatter (PnL vs frequency, sized by trade size, colored by cluster)
fig, ax = plt.subplots(figsize=(8, 5.5))
scatter = ax.scatter(
    cluster_df["avg_trades_per_day"], cluster_df["avg_daily_pnl"],
    c=cluster_df["archetype_cluster"], cmap="Set2",
    s=cluster_df["avg_trade_size"] / 50, alpha=0.75, edgecolor="black", linewidth=0.5,
)
ax.set_xlabel("Avg Trades / Day")
ax.set_ylabel("Avg Daily PnL (USD)")
ax.set_title(f"Trader Behavioral Archetypes (k={best_k} clusters)\nBubble size = avg trade size")
ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")
legend1 = ax.legend(*scatter.legend_elements(), title="Cluster", loc="upper right")
ax.add_artist(legend1)
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/09_trader_archetypes.png")
plt.close()

report["archetype_silhouette_scores"] = sil_scores
report["archetype_selected_k"] = int(best_k)

with open("outputs/data_prep_report.json", "w") as f:
    json.dump(report, f, indent=2, default=str)

print("\n\nAll outputs saved to outputs/ and charts/")
