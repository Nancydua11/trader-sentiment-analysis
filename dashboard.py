"""
Streamlit dashboard — Trader Performance vs Market Sentiment
Primetrade.ai Data Science/Analytics Intern Assignment (Bonus)

Run with: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

st.set_page_config(page_title="Trader Sentiment Dashboard", layout="wide")

st.title("📊 Trader Performance vs Market Sentiment")
st.caption("Hyperliquid trade data (32 accounts) vs. Bitcoin Fear/Greed Index")


@st.cache_data
def load_data():
    trades = pd.read_csv("data/historical_data.csv")
    fg = pd.read_csv("data/fear_greed_index.csv")

    trades["datetime"] = pd.to_datetime(trades["Timestamp IST"], format="%d-%m-%Y %H:%M")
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
    merged = merged.dropna(subset=["classification"])

    merged["is_closing_trade"] = merged["Closed PnL"] != 0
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
        )
        .reset_index()
    )
    daily_account["win_rate"] = np.where(
        daily_account["n_closing_trades"] > 0,
        daily_account["n_wins"] / daily_account["n_closing_trades"], np.nan
    )
    daily_account["long_short_ratio"] = np.where(
        daily_account["n_sell"] > 0, daily_account["n_buy"] / daily_account["n_sell"], np.nan
    )

    account_summary = (
        daily_account.groupby("Account")
        .agg(total_pnl=("daily_pnl", "sum"), avg_daily_pnl=("daily_pnl", "mean"),
             avg_trades_per_day=("n_trades", "mean"), avg_trade_size=("avg_trade_size_usd", "mean"),
             avg_win_rate=("win_rate", "mean"))
        .reset_index()
    )
    size_median = account_summary["avg_trade_size"].median()
    freq_median = account_summary["avg_trades_per_day"].median()
    account_summary["size_segment"] = np.where(account_summary["avg_trade_size"] >= size_median,
                                                "High Exposure", "Low Exposure")
    account_summary["freq_segment"] = np.where(account_summary["avg_trades_per_day"] >= freq_median,
                                                "Frequent Trader", "Infrequent Trader")
    account_summary["consistency_segment"] = np.where(
        (account_summary["avg_win_rate"] >= account_summary["avg_win_rate"].median()) & (account_summary["total_pnl"] > 0),
        "Consistent Winner", "Inconsistent / Net Loser"
    )

    daily_account = daily_account.merge(
        account_summary[["Account", "size_segment", "freq_segment", "consistency_segment"]],
        on="Account", how="left"
    )
    return daily_account, account_summary


daily_account, account_summary = load_data()

order = ["Fear", "Neutral", "Greed"]
colors = {"Fear": "#c0392b", "Neutral": "#7f8c8d", "Greed": "#27ae60"}

# --- Sidebar filters ---
st.sidebar.header("Filters")
size_filter = st.sidebar.multiselect("Exposure segment", ["High Exposure", "Low Exposure"],
                                      default=["High Exposure", "Low Exposure"])
freq_filter = st.sidebar.multiselect("Frequency segment", ["Frequent Trader", "Infrequent Trader"],
                                      default=["Frequent Trader", "Infrequent Trader"])
consistency_filter = st.sidebar.multiselect("Consistency segment", ["Consistent Winner", "Inconsistent / Net Loser"],
                                             default=["Consistent Winner", "Inconsistent / Net Loser"])

filtered = daily_account[
    daily_account["size_segment"].isin(size_filter)
    & daily_account["freq_segment"].isin(freq_filter)
    & daily_account["consistency_segment"].isin(consistency_filter)
]

st.sidebar.metric("Trader-days in view", f"{len(filtered):,}")

# --- Top KPIs ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Avg Daily PnL", f"${filtered['daily_pnl'].mean():,.0f}")
col2.metric("Avg Win Rate", f"{filtered['win_rate'].mean()*100:.1f}%")
col3.metric("Avg Trades/Day", f"{filtered['n_trades'].mean():.1f}")
col4.metric("Avg Trade Size", f"${filtered['avg_trade_size_usd'].mean():,.0f}")

st.divider()

# --- PnL by sentiment ---
c1, c2 = st.columns(2)
with c1:
    st.subheader("Avg Daily PnL by Sentiment")
    perf = filtered.groupby("sentiment_bucket")["daily_pnl"].mean().reindex(order)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(perf.index, perf.values, color=[colors[k] for k in perf.index])
    ax.axhline(0, color="black", linewidth=0.8)
    st.pyplot(fig)

with c2:
    st.subheader("Win Rate by Sentiment")
    wr = filtered.groupby("sentiment_bucket")["win_rate"].mean().reindex(order)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(wr.index, wr.values, color=[colors[k] for k in wr.index])
    st.pyplot(fig)

c3, c4 = st.columns(2)
with c3:
    st.subheader("Trade Frequency by Sentiment")
    freq = filtered.groupby("sentiment_bucket")["n_trades"].mean().reindex(order)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(freq.index, freq.values, color=[colors[k] for k in freq.index])
    st.pyplot(fig)

with c4:
    st.subheader("Long/Short Ratio by Sentiment")
    ls = filtered.groupby("sentiment_bucket")["long_short_ratio"].mean().reindex(order)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(ls.index, ls.values, color=[colors[k] for k in ls.index])
    ax.axhline(1, color="black", linestyle="--", linewidth=0.8)
    st.pyplot(fig)

st.divider()
st.subheader("Per-Account Summary (current filter)")
st.dataframe(
    account_summary[account_summary["Account"].isin(filtered["Account"].unique())]
    .sort_values("total_pnl", ascending=False),
    use_container_width=True,
)

st.caption("Data: Hyperliquid trade history + Bitcoin Fear/Greed Index. "
           "See WRITEUP.md for full methodology, significance tests, and strategy recommendations.")
