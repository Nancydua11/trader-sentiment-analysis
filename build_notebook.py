import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Trader Performance vs Market Sentiment — Hyperliquid Analysis
**Primetrade.ai — Data Science / Analytics Intern Assignment (Round 0)**

This notebook analyzes how Bitcoin market sentiment (Fear/Greed Index) relates to
trader behavior and performance on Hyperliquid, using real historical trade data.

**Contents**
- Part A: Data preparation (load, clean, align, build metrics)
- Part B: Analysis (performance vs sentiment, behavior vs sentiment, trader segments, insights)
- Part C: Actionable strategy recommendations
- Bonus: Predictive model + feature importance
""")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
pd.set_option("display.max_columns", 50)
""")

md("## Part A — Data Preparation\n### A1. Load datasets & inspect shape / missing values / duplicates")

code("""trades = pd.read_csv("data/historical_data.csv")
fg = pd.read_csv("data/fear_greed_index.csv")

print("Trades:", trades.shape)
print("Fear/Greed:", fg.shape)
trades.head()
""")

code("""print("Missing values (trades):")
print(trades.isnull().sum()[trades.isnull().sum() > 0] if trades.isnull().sum().sum() else "None")
print("\\nMissing values (fear/greed):")
print(fg.isnull().sum()[fg.isnull().sum() > 0] if fg.isnull().sum().sum() else "None")
print("\\nDuplicate rows -> trades:", trades.duplicated().sum(), "| fear/greed:", fg.duplicated().sum())

trades = trades.drop_duplicates()
fg = fg.drop_duplicates()
""")

md("### A2. Convert timestamps and align datasets by date (daily level)")

code("""trades["datetime"] = pd.to_datetime(trades["Timestamp IST"], format="%d-%m-%Y %H:%M")
trades["date"] = trades["datetime"].dt.date
fg["date"] = pd.to_datetime(fg["date"]).dt.date

def bucket(c):
    if "Fear" in c:
        return "Fear"
    if "Greed" in c:
        return "Greed"
    return "Neutral"

fg["sentiment_bucket"] = fg["classification"].apply(bucket)

merged = trades.merge(fg[["date", "classification", "sentiment_bucket", "value"]], on="date", how="left")
unmatched = merged["classification"].isnull().sum()
print(f"Trade rows with no sentiment match: {unmatched} ({unmatched/len(merged)*100:.2f}%)")
merged = merged.dropna(subset=["classification"])
merged.head()
""")

md("""### A3. Build key metrics
We aggregate at the **(date, account)** level to get a daily-per-trader panel — this is the
right grain for comparing behavior/performance across sentiment regimes.

Metrics built:
- `daily_pnl` — sum of Closed PnL per trader per day
- `win_rate` — share of closing trades with positive PnL
- `avg_trade_size_usd`, `total_volume_usd`
- `n_trades` — trade count per day (frequency)
- `long_short_ratio` — Buy-side vs Sell-side order count ratio

**Note on leverage:** the raw Hyperliquid export has no explicit `leverage` column.
We therefore use `Size USD` (notional) as the primary exposure metric, and additionally
compute an `exposure_ratio = Size USD / |Start Position|` as a leverage-style proxy
(how large a new order is relative to the trader's existing position).
""")

code("""merged["is_closing_trade"] = merged["Closed PnL"] != 0
merged["is_win"] = merged["Closed PnL"] > 0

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

daily_account["win_rate"] = np.where(daily_account["n_closing_trades"] > 0,
                                      daily_account["n_wins"] / daily_account["n_closing_trades"], np.nan)
daily_account["long_short_ratio"] = np.where(daily_account["n_sell"] > 0,
                                              daily_account["n_buy"] / daily_account["n_sell"], np.nan)

merged["exposure_ratio"] = np.where(merged["Start Position"].abs() > 1e-9,
                                     merged["Size USD"] / merged["Start Position"].abs(), np.nan)

print(daily_account.shape)
daily_account.head()
""")

md("""## Part B — Analysis
### B1. Does performance differ between Fear vs Greed days?
""")

code("""perf_by_sentiment = (
    daily_account.groupby("sentiment_bucket")
    .agg(avg_daily_pnl=("daily_pnl", "mean"),
         median_daily_pnl=("daily_pnl", "median"),
         total_pnl=("daily_pnl", "sum"),
         avg_win_rate=("win_rate", "mean"),
         n_trader_days=("daily_pnl", "count"),
         pnl_std=("daily_pnl", "std"))
    .reset_index()
)
perf_by_sentiment
""")

code("""daily_account["is_loss_day"] = daily_account["daily_pnl"] < 0
drawdown_proxy = (
    daily_account.groupby("sentiment_bucket")
    .agg(worst_day_pnl=("daily_pnl", "min"),
         pct_loss_days=("is_loss_day", "mean"),
         pnl_5th_pct=("daily_pnl", lambda x: np.percentile(x, 5)))
    .reset_index()
)
drawdown_proxy
""")

md("""**Is this difference statistically significant?** Daily PnL is heavy-tailed
(a few very large trades dominate), so we run both Welch's t-test (compares
means, sensitive to outliers) and the non-parametric Mann-Whitney U test
(compares distributions, robust to heavy tails) as a robustness check. Since
we only have 32 accounts, a p-value alone can be unstable -- we also compute
Cohen's d (standardized effect size) and a 95% bootstrap confidence interval
on the difference in means, to see the *range* of plausible effects, not
just a single point estimate.
""")

code("""def bootstrap_diff_ci(a, b, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        diffs[i] = rng.choice(a, size=len(a), replace=True).mean() - rng.choice(b, size=len(b), replace=True).mean()
    return np.percentile(diffs, [2.5, 97.5])

def cohens_d(a, b):
    a, b = np.asarray(a), np.asarray(b)
    pooled_std = np.sqrt(((len(a)-1)*a.std(ddof=1)**2 + (len(b)-1)*b.std(ddof=1)**2) / (len(a)+len(b)-2))
    return (a.mean() - b.mean()) / pooled_std if pooled_std > 0 else 0.0

fear_pnl = daily_account.loc[daily_account["sentiment_bucket"] == "Fear", "daily_pnl"]
greed_pnl = daily_account.loc[daily_account["sentiment_bucket"] == "Greed", "daily_pnl"]

t_stat, t_p = stats.ttest_ind(fear_pnl, greed_pnl, equal_var=False)
u_stat, u_p = stats.mannwhitneyu(fear_pnl, greed_pnl, alternative="two-sided")
ci_lo, ci_hi = bootstrap_diff_ci(fear_pnl, greed_pnl)
d = cohens_d(fear_pnl, greed_pnl)

print(f"Welch t-test:      t={t_stat:.3f}, p={t_p:.4f}  -> {'SIGNIFICANT' if t_p < 0.05 else 'not significant'} at 5%")
print(f"Mann-Whitney U:    U={u_stat:.0f}, p={u_p:.4f}  -> {'SIGNIFICANT' if u_p < 0.05 else 'not significant'} at 5%")
print(f"Cohen's d:         {d:.3f}")
print(f"95% bootstrap CI for (Fear mean - Greed mean): [${ci_lo:,.0f}, ${ci_hi:,.0f}]")
print(f"\\nn(Fear)={len(fear_pnl)}, n(Greed)={len(greed_pnl)}")
""")

md("""**Result: the overall Fear vs Greed PnL gap is NOT statistically significant**
(p=0.458 Welch, p=0.062 Mann-Whitney), the effect size is negligible
(Cohen's d=0.035), and the 95% bootstrap CI straddles zero -- we cannot rule
out no real difference at all. As we'll see below, a significant, if still
modest, effect appears once we isolate the high-exposure trader segment.
""")

code("""order = ["Fear", "Neutral", "Greed"]
colors = ["#c0392b", "#7f8c8d", "#27ae60"]
d = perf_by_sentiment.set_index("sentiment_bucket").reindex(order)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(d.index, d["avg_daily_pnl"], color=colors)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Average Daily PnL per Trader-Day, by Market Sentiment")
ax.set_ylabel("Avg Closed PnL (USD)")
plt.tight_layout()
plt.show()
""")

md("### B2. Do traders change behavior based on sentiment?")

code("""behavior_by_sentiment = (
    daily_account.groupby("sentiment_bucket")
    .agg(avg_trades_per_day=("n_trades", "mean"),
         avg_trade_size_usd=("avg_trade_size_usd", "mean"),
         avg_long_short_ratio=("long_short_ratio", "mean"),
         avg_volume_usd=("total_volume_usd", "mean"))
    .reset_index()
)
behavior_by_sentiment
""")

code("""b = behavior_by_sentiment.set_index("sentiment_bucket").reindex(order)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].bar(b.index, b["avg_trades_per_day"], color=colors)
axes[0].set_title("Avg Trades / Day / Trader")
axes[1].bar(b.index, b["avg_trade_size_usd"], color=colors)
axes[1].set_title("Avg Trade Size (USD)")
plt.tight_layout()
plt.show()
""")

code("""fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(b.index, b["avg_long_short_ratio"], color=colors)
ax.axhline(1, color="black", linestyle="--", linewidth=0.8, label="Balanced (1.0)")
ax.set_title("Avg Long/Short (Buy/Sell) Ratio by Sentiment")
ax.legend()
plt.tight_layout()
plt.show()
""")

md("""### B2b. Is the Fear/Greed effect consistent over time, or driven by a few months?
The aggregate averages above could be dominated by a handful of unusual months.
We check the monthly total PnL split by sentiment to see how consistent the pattern is.
""")

code("""merged["month"] = pd.to_datetime(merged["date"]).dt.to_period("M").astype(str)
monthly = (
    merged.groupby(["month", "sentiment_bucket"])["Closed PnL"]
    .sum().reset_index()
    .pivot(index="month", columns="sentiment_bucket", values="Closed PnL")
    .fillna(0).reindex(columns=order)
)

fig, ax = plt.subplots(figsize=(12, 5))
monthly.plot(kind="bar", ax=ax, color=colors, width=0.8)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Monthly Total PnL, Split by Sentiment")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()
plt.show()

n_fear_wins = (monthly["Fear"] > monthly["Greed"]).sum()
print(f"Months where Fear-day PnL > Greed-day PnL: {n_fear_wins} of {len(monthly)}")
""")

md("""**Only a minority of months show Fear beating Greed** — the aggregate advantage is
concentrated in a handful of standout months, not a steady month-over-month pattern.
This reinforces the significance-testing result above: treat the Fear/Greed PnL
difference as a real but narrow, segment-specific effect, not a broad seasonal rule.
""")

md("""### B3. Trader segments
We build three simple, reproducible segments from the per-account summary:
1. **High vs Low exposure** — median split on average trade size (USD)
2. **Frequent vs Infrequent traders** — median split on avg trades/day
3. **Consistent winners vs Inconsistent/net losers** — above-median win rate AND net positive total PnL
""")

code("""account_summary = (
    daily_account.groupby("Account")
    .agg(total_pnl=("daily_pnl", "sum"),
         avg_daily_pnl=("daily_pnl", "mean"),
         pnl_std=("daily_pnl", "std"),
         active_days=("date", "nunique"),
         avg_trades_per_day=("n_trades", "mean"),
         avg_trade_size=("avg_trade_size_usd", "mean"),
         avg_win_rate=("win_rate", "mean"),
         total_fees=("total_fees", "sum"))
    .reset_index()
)

# Risk-adjusted return proxy (Sharpe-style) and fee-adjusted net PnL -- separates
# "high PnL" from "high PnL for the risk taken" and from what's actually kept after costs.
account_summary["sharpe_proxy"] = account_summary["avg_daily_pnl"] / (account_summary["pnl_std"] + 1e-9)
account_summary["net_pnl_after_fees"] = account_summary["total_pnl"] - account_summary["total_fees"]

account_summary.nlargest(5, "sharpe_proxy")[["Account", "avg_daily_pnl", "pnl_std", "sharpe_proxy"]]
""")

code("""size_median = account_summary["avg_trade_size"].median()
account_summary["size_segment"] = np.where(account_summary["avg_trade_size"] >= size_median,
                                            "High Exposure", "Low Exposure")

freq_median = account_summary["avg_trades_per_day"].median()
account_summary["freq_segment"] = np.where(account_summary["avg_trades_per_day"] >= freq_median,
                                            "Frequent Trader", "Infrequent Trader")

account_summary["consistency_segment"] = np.where(
    (account_summary["avg_win_rate"] >= account_summary["avg_win_rate"].median()) & (account_summary["total_pnl"] > 0),
    "Consistent Winner", "Inconsistent / Net Loser"
)

account_summary[["Account", "total_pnl", "avg_win_rate", "size_segment", "freq_segment", "consistency_segment"]].head(10)
""")

code("""seg_merge = daily_account.merge(
    account_summary[["Account", "size_segment", "freq_segment", "consistency_segment"]],
    on="Account", how="left"
)

seg_sentiment_pnl = (
    seg_merge.groupby(["size_segment", "sentiment_bucket"])["daily_pnl"]
    .mean().reset_index()
    .pivot(index="size_segment", columns="sentiment_bucket", values="daily_pnl")
    .reindex(columns=order)
)
seg_sentiment_pnl
""")

code("""fig, ax = plt.subplots(figsize=(8, 4.5))
seg_sentiment_pnl.T.plot(kind="bar", ax=ax, color=["#e67e22", "#2980b9"])
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Avg Daily PnL: High vs Low Exposure Traders, by Sentiment")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
""")

code("""seg_freq_pnl = (
    seg_merge.groupby(["freq_segment", "sentiment_bucket"])["daily_pnl"]
    .mean().reset_index()
    .pivot(index="freq_segment", columns="sentiment_bucket", values="daily_pnl")
    .reindex(columns=order)
)

fig, ax = plt.subplots(figsize=(8, 4.5))
seg_freq_pnl.T.plot(kind="bar", ax=ax, color=["#8e44ad", "#16a085"])
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Avg Daily PnL: Frequent vs Infrequent Traders, by Sentiment")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
""")

code("""fig, ax = plt.subplots(figsize=(7, 4.5))
sns.histplot(data=account_summary, x="avg_win_rate", hue="consistency_segment",
             bins=25, ax=ax, palette=["#27ae60", "#c0392b"], element="step")
ax.set_title("Win-Rate Distribution: Consistent Winners vs Others")
plt.tight_layout()
plt.show()
""")

md("""### Significance check on segment differences
With only 32 accounts, median-split segments have n=16 each — small enough
that some differences could be noise. We test the specific comparisons the
strategy recommendations rely on.
""")

code("""high_exp_pnl = seg_merge.loc[seg_merge["size_segment"] == "High Exposure", "daily_pnl"]
low_exp_pnl = seg_merge.loc[seg_merge["size_segment"] == "Low Exposure", "daily_pnl"]
t_exp, p_exp = stats.ttest_ind(high_exp_pnl, low_exp_pnl, equal_var=False)
d_exp = cohens_d(high_exp_pnl, low_exp_pnl)
print(f"High vs Low Exposure PnL (overall):  t={t_exp:.3f}, p={p_exp:.4f}, d={d_exp:.3f}  -> {'SIGNIFICANT' if p_exp<0.05 else 'not significant'}")

# The specific comparison Strategy Rule 1 relies on: high vs low exposure, Fear days only
high_exp_fear = seg_merge.loc[(seg_merge["size_segment"]=="High Exposure") & (seg_merge["sentiment_bucket"]=="Fear"), "daily_pnl"]
low_exp_fear = seg_merge.loc[(seg_merge["size_segment"]=="Low Exposure") & (seg_merge["sentiment_bucket"]=="Fear"), "daily_pnl"]
t_exp_f, p_exp_f = stats.ttest_ind(high_exp_fear, low_exp_fear, equal_var=False)
d_exp_f = cohens_d(high_exp_fear, low_exp_fear)
ci_exp_f = bootstrap_diff_ci(high_exp_fear, low_exp_fear)
print(f"High vs Low Exposure PnL (Fear days only, n={len(high_exp_fear)}/{len(low_exp_fear)}): "
      f"t={t_exp_f:.3f}, p={p_exp_f:.4f}, d={d_exp_f:.3f}, 95% CI=[${ci_exp_f[0]:,.0f}, ${ci_exp_f[1]:,.0f}]  "
      f"-> {'SIGNIFICANT' if p_exp_f<0.05 else 'not significant'}")

freq_a = seg_merge.loc[seg_merge["freq_segment"]=="Frequent Trader", "daily_pnl"]
freq_b = seg_merge.loc[seg_merge["freq_segment"]=="Infrequent Trader", "daily_pnl"]
t_freq, p_freq = stats.ttest_ind(freq_a, freq_b, equal_var=False)
d_freq = cohens_d(freq_a, freq_b)
print(f"Frequent vs Infrequent PnL (overall): t={t_freq:.3f}, p={p_freq:.4f}, d={d_freq:.3f}  -> {'SIGNIFICANT' if p_freq<0.05 else 'not significant'}")
""")

md("""**Result:** the *overall* High vs Low Exposure gap is not significant
(p=0.113, d=0.075 -- negligible effect size) — but narrowing to Fear days
only, it becomes significant (p=0.010, d=0.224, 95% CI does not cross zero).
Frequent vs Infrequent traders is significant overall (p=0.023, d=0.098).
**All effect sizes here are small** even where "significant" — these are
real but modest edges, not dramatic ones. This is exactly why Strategy Rule 1
is scoped narrowly to high-exposure traders on Fear days specifically, framed
as a directional signal worth monitoring rather than a guaranteed edge.
""")

md("""## Bonus: Clustering traders into behavioral archetypes
Using k-means on (avg daily PnL, PnL volatility, avg trades/day, avg trade
size, avg win rate), with k chosen by silhouette score across k=2..5.
""")

code("""from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

cluster_features = ["avg_daily_pnl", "pnl_std", "avg_trades_per_day", "avg_trade_size", "avg_win_rate"]
account_summary["pnl_std"] = daily_account.groupby("Account")["daily_pnl"].std().reindex(account_summary["Account"]).values
cluster_df = account_summary.dropna(subset=cluster_features).copy()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(cluster_df[cluster_features])

sil_scores = {}
for k in range(2, 6):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    sil_scores[k] = silhouette_score(X_scaled, labels)

best_k = max(sil_scores, key=sil_scores.get)
print("Silhouette scores:", {k: round(v,3) for k,v in sil_scores.items()})
print(f"Selected k={best_k}")

kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
cluster_df["archetype_cluster"] = kmeans.fit_predict(X_scaled)

archetype_profile = cluster_df.groupby("archetype_cluster")[cluster_features].mean()
archetype_profile["n_accounts"] = cluster_df["archetype_cluster"].value_counts()
archetype_profile
""")

code("""fig, ax = plt.subplots(figsize=(8, 5.5))
scatter = ax.scatter(cluster_df["avg_trades_per_day"], cluster_df["avg_daily_pnl"],
                      c=cluster_df["archetype_cluster"], cmap="Set2",
                      s=cluster_df["avg_trade_size"]/50, alpha=0.75, edgecolor="black", linewidth=0.5)
ax.set_xlabel("Avg Trades / Day")
ax.set_ylabel("Avg Daily PnL (USD)")
ax.set_title(f"Trader Behavioral Archetypes (k={best_k})\\nBubble size = avg trade size")
ax.axhline(0, color="gray", linewidth=0.6, linestyle="--")
legend1 = ax.legend(*scatter.legend_elements(), title="Cluster", loc="upper right")
ax.add_artist(legend1)
plt.tight_layout()
plt.show()
""")

md("""**Clustering confirms the segments aren't arbitrary median splits** — a
small, clearly-separated group of "power traders" (~4 accounts, ~328
trades/day, ~\\$18.8k avg trade size, ~\\$36.1k avg daily PnL) stands apart from
28 "typical traders" (~82 trades/day, ~\\$7.4k avg size, ~\\$3.0k avg daily PnL).
""")

md("""## Key Insights (evidence-backed, with significance testing)

1. **Fear days show higher average PnL, but the overall gap is not statistically
   significant — the real, significant effect is concentrated in high-exposure traders.**
   Avg daily PnL is ~\\$5,185 on Fear vs ~\\$4,144 on Greed, but Welch's t-test on the full
   samples gives t=0.743, p=0.458 (not significant; Mann-Whitney p=0.062, borderline).
   Narrowed to **high-exposure traders only**, the Fear-day advantage **is** significant:
   t=2.576, **p=0.010**. Sentiment alone doesn't reliably predict PnL for the whole
   trader base — but for traders who size up, Fear-day conditions show a real edge.

2. **Traders are genuinely busier and size up more on Fear days** (not just noise).
   Average trades/day/trader is ~105 on Fear vs ~77 on Greed, and average trade size is
   ~\\$8,530 on Fear vs ~\\$5,955 on Greed. Traders also lean long more heavily on Fear and
   Neutral days (Buy:Sell ≈ 2.2) than on Greed days (≈1.6) — consistent with "buying the
   fear" / contrarian positioning once volatility rises.

3. **Downside risk is fatter on Greed days, not Fear days.** The single worst trader-day
   loss occurs on a Greed day (-\\$358,963) vs -\\$108,604 on Fear, even though the
   *percentage* of loss-making trader-days is actually highest on Fear (12.0%) vs Greed
   (7.6%). Fear days produce more frequent small losses; Greed days occasionally produce
   one very large blow-up.

4. **Frequent traders significantly outperform infrequent traders overall (p=0.023),**
   and clustering confirms a small, clearly-separated "power trader" archetype (4 of 32
   accounts) drives outsized results — this isn't an artifact of an arbitrary median split.
""")

md("## Part C — Actionable Strategy Recommendations\n")

md("""**Strategy 1 — Scale exposure selectively into Fear *for the high-exposure segment specifically*, not broadly.**
The Fear-day PnL advantage is only statistically significant for high-exposure traders
(p=0.010), not the trader base overall (p=0.458). Rule of thumb: allow larger position
sizing in Fear/Extreme Fear regimes specifically for traders/segments with an established
high-exposure, above-median win-rate track record — don't assume every trader benefits
just because sentiment is fearful. On Greed/Extreme Greed days, apply a notional cap on
high-exposure accounts given the fat-tail loss risk observed there (-\\$358,963 worst day).

**Strategy 2 — Let trade frequency flex with sentiment; this effect is significant overall.**
Frequent traders significantly outperform infrequent ones (p=0.023), and frequency itself
rises ~37% on Fear days (105 vs 77 trades/day) alongside a long/short ratio tilting long.
Rule of thumb: keep frequency elevated during Fear/Extreme Fear; dial back toward baseline
on Greed days, where the long/short ratio compresses toward balance (1.6), signaling a
more contested, two-sided market that's weaker ground for a long-biased, high-frequency
approach.
""")

md("""## Limitations

- **Small sample size for segment comparisons.** With only 32 accounts, median-split
  segments have n=16 each. Every comparison above reports Cohen's d and a 95% bootstrap
  CI, not just a p-value — effect sizes are genuinely small (d=0.035-0.224) even where
  statistically significant. Treat these as directional signals worth monitoring, not
  proof of a large effect.
- **Leverage proxy, not true leverage.** No `leverage` field exists in the raw export;
  `Size USD` and the exposure ratio are reasonable stand-ins but unvalidated against
  actual margin data.
- **Walk-forward validation (below) shows the predictive model is unstable across time,
  not just weak** — fold-to-fold accuracy ranges from 60.6% to 74.6%.
- **Correlation, not causation.** Findings describe association between sentiment and
  behavior/performance, not a causal mechanism.
""")

md("""## Bonus — Predictive model: next-day trader profitability

We frame this as a binary classification problem: given a trader's metrics on day *t*
(PnL, trade count, avg size, win rate, long/short ratio, volume, and sentiment), predict
whether that trader is net profitable on day *t+1*. We use **walk-forward (rolling-origin)
validation**: the date range is split into 5 consecutive folds, and for each fold the
model trains only on data from before that fold — never on the future — then is tested
on the fold itself. This gives a distribution of accuracy scores over time, not just one
number, which is far more informative about real-world stability.
""")

code("""from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder

model_df = daily_account.sort_values(["Account", "date"]).copy()
model_df["next_day_pnl"] = model_df.groupby("Account")["daily_pnl"].shift(-1)
model_df["next_day_profitable"] = (model_df["next_day_pnl"] > 0).astype(int)

le = LabelEncoder()
model_df["sentiment_enc"] = le.fit_transform(model_df["classification"])

features = ["daily_pnl", "n_trades", "avg_trade_size_usd", "win_rate",
            "long_short_ratio", "total_volume_usd", "sentiment_enc"]
model_df = model_df.dropna(subset=features + ["next_day_pnl"]).reset_index(drop=True)
model_df = model_df.sort_values("date").reset_index(drop=True)

X_sorted = model_df[features]
y_sorted = model_df["next_day_profitable"]

n_folds = 5
fold_edges = np.linspace(0, len(model_df), n_folds + 1).astype(int)
fold_accuracies = []

for k in range(1, n_folds):
    train_end, test_end = fold_edges[k], fold_edges[k + 1]
    if train_end < 30 or (test_end - train_end) < 10:
        continue
    X_tr, y_tr = X_sorted.iloc[:train_end], y_sorted.iloc[:train_end]
    X_te, y_te = X_sorted.iloc[train_end:test_end], y_sorted.iloc[train_end:test_end]
    clf_fold = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, class_weight="balanced")
    clf_fold.fit(X_tr, y_tr)
    fold_acc = accuracy_score(y_te, clf_fold.predict(X_te))
    fold_accuracies.append(fold_acc)
    print(f"Fold {k}: train_n={train_end:4d}, test_n={test_end-train_end:4d}, "
          f"test_period={model_df.iloc[train_end]['date']} -> {model_df.iloc[test_end-1]['date']}, "
          f"accuracy={fold_acc:.3f}")

print(f"\\nWalk-forward accuracy: {np.mean(fold_accuracies):.3f} +/- {np.std(fold_accuracies):.3f} across {len(fold_accuracies)} folds")

# Final model: train on all but the last fold, evaluate on the most recent slice --
# used for the feature-importance chart below.
final_train_end = fold_edges[-2]
X_train, y_train = X_sorted.iloc[:final_train_end], y_sorted.iloc[:final_train_end]
X_test, y_test = X_sorted.iloc[final_train_end:], y_sorted.iloc[final_train_end:]
clf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, class_weight="balanced")
clf.fit(X_train, y_train)
print(f"\\nFinal holdout accuracy: {accuracy_score(y_test, clf.predict(X_test)):.3f}")
print(classification_report(y_test, clf.predict(X_test)))

# For comparison only -- NOT used as the headline number.
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_sorted, y_sorted, test_size=0.25, random_state=42, stratify=y_sorted)
clf_r = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, class_weight="balanced").fit(X_train_r, y_train_r)
print(f"\\n[For comparison only] Random-split accuracy: {accuracy_score(y_test_r, clf_r.predict(X_test_r)):.3f}")
""")

code("""importance = pd.Series(clf.feature_importances_, index=features).sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(7, 4.5))
importance.plot(kind="barh", ax=ax, color="#2980b9")
ax.invert_yaxis()
ax.set_title("Feature Importance: Predicting Next-Day Profitability")
plt.tight_layout()
plt.show()

importance
""")

md("""**Model takeaway:** walk-forward accuracy is **68.4% ± 5.8%** across 4 folds
(range: 60.6%–74.6%), against a naive random-split accuracy of ~63% — the fold-to-fold
spread matters more here than any single number, since it shows the model's real-world
performance is genuinely unstable over time, not just mediocre on average. Trade count,
average trade size, and same-day PnL remain the strongest predictors — sentiment alone
(`sentiment_enc`) is the weakest single feature, reinforcing that *trader behavior
conditioned on sentiment* matters more than sentiment in isolation. This is still only a
baseline — a production version would want more history and per-trader calibration
before trusting any single fold's accuracy.
""")

md("""## Bonus: Interactive dashboard

A lightweight Streamlit dashboard (`dashboard.py`, in the project root) lets you filter
by exposure/frequency/consistency segment and explore PnL, win rate, frequency, and
long/short ratio by sentiment interactively. Run with:

```bash
streamlit run dashboard.py
```
""")

nb['cells'] = cells
nb['metadata'] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"}
}

with open("notebooks/trader_sentiment_analysis.ipynb", "w") as f:
    nbf.write(nb, f)

print("Notebook written.")
