"""Streamlit dashboard. Start it with: python run.py"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from predictor import data
from predictor.backtest import run_backtest, summarise
from predictor.model import accuracy_by_confidence, candidate_models, train_and_evaluate

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
STOCKS = {
    "Reliance Industries": "RELIANCE.NS", "TCS": "TCS.NS", "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS", "State Bank of India": "SBIN.NS", "ITC": "ITC.NS",
    "Apple": "AAPL", "Microsoft": "MSFT", "Other (type a symbol)": "",
}

st.set_page_config(page_title="Stock Direction Predictor", page_icon="📈", layout="wide")


def style(fig: go.Figure, height: int = 360, **layout) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=8, r=8, t=36, b=8), plot_bgcolor="white",
        paper_bgcolor="white", font=dict(color=INK, size=13), hovermode="x unified",
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), **layout,
    )
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2", tickfont_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickfont_color=MUTED)
    return fig


def line(name: str, series: pd.Series, color: str, fmt: str = ",.2f") -> go.Scatter:
    return go.Scatter(x=series.index, y=series, name=name, mode="lines",
                      line=dict(color=color, width=2), hovertemplate=f"%{{y:{fmt}}}")


@st.cache_data(ttl=3600, show_spinner=False)
def fetch(ticker: str, period: str) -> pd.DataFrame:
    return data.load_yahoo(ticker, period)


@st.cache_data(show_spinner=False, max_entries=30)
def analyse(prices: pd.DataFrame, horizon: int, model_name: str | None, kind: str):
    return train_and_evaluate(prices, horizon, model_name, kind=kind)


# ---------- Sidebar ----------
with st.sidebar:
    st.header("Settings")
    source = st.radio("Price data", ["Live (Yahoo Finance)", "Offline sample", "Upload CSV"])
    ticker, period, sample, upload = "", "5y", "", None
    if source.startswith("Live"):
        choice = st.selectbox("Stock", list(STOCKS))
        ticker = STOCKS[choice] or st.text_input("Symbol", placeholder="e.g. TATAMOTORS.NS")
        period = st.selectbox("History", ["3y", "5y", "10y"], index=1)
    elif source == "Offline sample":
        sample = st.selectbox("Stock", data.list_samples())
        st.caption("Real daily prices, February 2013 to February 2018.")
    else:
        upload = st.file_uploader("CSV with date, open, high, low, close, volume", type="csv")
    kind = st.radio("What to predict", ["direction", "trend"], format_func={
        "direction": "Price direction (up or down)",
        "trend": "Trend (above or below 50-day average)"}.get)
    horizon = st.selectbox("How far ahead", [1, 5], index=int(kind == "trend"), key=f"horizon_{kind}",
                           format_func=lambda d: "1 trading day" if d == 1 else f"{d} trading days")
    picked = st.selectbox("Model", ["Best in cross-validation", *candidate_models()])
    cost = st.slider("Trading cost per trade (%)", 0.0, 0.5, 0.1, 0.05) / 100

st.title("Stock Price Movement Direction Predictor")
st.caption("Predicts whether a share price will close higher or lower, and shows how reliable "
           "that prediction has been. Built for learning; not investment advice.")

# ---------- Load and train ----------
try:
    if source.startswith("Live"):
        if not ticker.strip():
            st.info("Enter a stock symbol in the sidebar.")
            st.stop()
        label = ticker.strip().upper()
        with st.spinner(f"Downloading {label}..."):
            prices = fetch(label, period)
    elif source == "Offline sample":
        label, prices = sample, data.load_sample(sample)
    else:
        if upload is None:
            st.info("Upload a CSV file in the sidebar.")
            st.stop()
        label, prices = upload.name, data.load_csv(upload)
    with st.spinner("Training and testing models..."):
        result = analyse(prices, horizon, None if picked.startswith("Best") else picked, kind)
except ValueError as error:
    st.error(str(error))
    if source.startswith("Live"):
        st.info("You can still use the app without internet: choose 'Offline sample'.")
    st.stop()

m = result.metrics
prob_up = result.latest_probability
is_trend = kind == "trend"
yes, no = ("Above", "Below") if is_trend else ("Up", "Down")
direction = yes if prob_up >= 0.5 else no
confidence = max(prob_up, 1 - prob_up)
days = "next trading day" if horizon == 1 else f"next {horizon} trading days"

# ---------- Headline ----------
when = "the next day's close" if horizon == 1 else f"the close {horizon} trading days ahead"
st.subheader(f"{label}: will {when} be above its 50-day average?" if is_trend
             else f"{label}: prediction for the {days}")
a, b, c, d = st.columns(4)
a.metric("Predicted trend" if is_trend else "Predicted direction", f"{'▲' if direction == yes else '▼'} {direction}")
b.metric("Model probability", f"{confidence:.1%}")
c.metric("Test accuracy", f"{m['accuracy']:.1%}", f"{(m['accuracy'] - m['baseline']) * 100:+.1f} pts vs baseline")
d.metric("Last close", f"{prices['close'].iloc[-1]:,.2f}")
st.caption(f"Based on prices up to {result.latest_date:%d %b %Y}. Model: {result.model_name}.")

if m["accuracy_low"] > m["baseline"]:
    st.success(f"On {len(result.test)} unseen days the model beat the baseline "
               f"({m['accuracy']:.1%} vs {m['baseline']:.1%}). Past results may not continue.")
else:
    st.warning(f"On {len(result.test)} unseen days accuracy was {m['accuracy']:.1%}, with a 95% range of "
               f"{m['accuracy_low']:.1%} to {m['accuracy_high']:.1%}. The baseline is {m['baseline']:.1%}, so "
               "there is no clear evidence that the model beats " +
               ("assuming today's trend continues." if is_trend else "always guessing the usual direction."))
if is_trend:
    st.info("Trend accuracy is high mainly because trends tend to continue for a few days. It does not mean "
            "the model can predict whether the price will rise.")

# ---------- Details ----------
overview, performance, simulation, method = st.tabs(
    ["Price history", "Model performance", "Trading simulation", "How it works"])

with overview:
    close = prices["close"]
    fig = go.Figure([line("Close", close, BLUE),
                     line("50-day average", close.rolling(50).mean(), ORANGE)])
    st.plotly_chart(style(fig, 420, yaxis_title="Price"), width="stretch")
    with st.expander("View the data"):
        st.dataframe(prices.sort_index(ascending=False), width="stretch")
        st.download_button("Download CSV", prices.to_csv(), f"{label}_prices.csv", "text/csv")

with performance:
    cols = st.columns(5)
    for col, (title, key) in zip(cols, [("Accuracy", "accuracy"), (f"Precision ({yes.lower()})", "precision"),
                                        (f"Recall ({yes.lower()})", "recall"), (f"F1 ({yes.lower()})", "f1"), ("ROC-AUC", "auc")]):
        col.metric(title, f"{m[key]:.3f}" if key == "auc" else f"{m[key]:.1%}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion matrix (test days)**")
        names = [no, yes]
        top = result.confusion.max()
        fig = go.Figure(go.Heatmap(
            z=result.confusion, x=names, y=names, showscale=False, xgap=2, ygap=2,
            colorscale=[[0, "#cce3fd"], [1, "#1757ac"]],
            hovertemplate="Actual %{y}, predicted %{x}: %{z} days<extra></extra>"))
        for i in range(2):
            for j in range(2):
                value = int(result.confusion[i, j])
                fig.add_annotation(x=names[j], y=names[i], text=str(value), showarrow=False,
                                   font=dict(size=20, color="white" if value > top * 0.55 else INK))
        fig = style(fig, 340, xaxis_title="Predicted", yaxis_title="Actual")
        fig.update_layout(hovermode="closest")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("**Most useful inputs (drop in ROC-AUC when shuffled)**")
        best = result.importance.head(8)[::-1]
        fig = go.Figure(go.Bar(x=best.values, y=best.index, orientation="h", marker_color=BLUE,
                               hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
        fig = style(fig, 340)
        fig.update_layout(hovermode="closest", bargap=0.35)
        fig.update_xaxes(showgrid=True, gridcolor=GRID)
        st.plotly_chart(fig, width="stretch")
    st.markdown("**Model comparison (walk-forward cross-validation on the training period)**")
    st.dataframe(result.cv_scores.rename(columns={"model": "Model", "cv_accuracy": "Accuracy", "cv_auc": "ROC-AUC"})
                 .style.format({"Accuracy": "{:.1%}", "ROC-AUC": "{:.3f}"}), hide_index=True, width="stretch")
    st.markdown("**Accuracy when only confident predictions count**")
    levels = accuracy_by_confidence(result.test)
    levels.columns = ["Minimum confidence", "Days", "Share of days", "Accuracy"]
    st.dataframe(levels.style.format({"Minimum confidence": "{:.0%}", "Share of days": "{:.0%}", "Accuracy": "{:.1%}"}),
                 hide_index=True, width="stretch")
    st.caption("Rows with few days are unreliable.")
    with st.expander("View every test prediction"):
        st.dataframe(result.test.sort_index(ascending=False), width="stretch")

with simulation:
    if is_trend:
        st.info("The simulation is only for price direction. Being above the 50-day average does not mean "
                "that the price will rise.")
    else:
        curve = run_backtest(prices, result.test, horizon, cost)
        fig = go.Figure([line("Model strategy", curve["strategy"] * 100, BLUE),
                         line("Buy and hold", curve["buy_and_hold"] * 100, ORANGE)])
        st.plotly_chart(style(fig, 380, yaxis_title="Value of 100 invested"), width="stretch")
        table = pd.DataFrame({"Model strategy": summarise(curve["strategy"]),
                              "Buy and hold": summarise(curve["buy_and_hold"])}).T
        table.columns = ["Total return", "Largest fall", "Sharpe ratio"]
        st.dataframe(table.style.format({"Total return": "{:.1%}", "Largest fall": "{:.1%}", "Sharpe ratio": "{:.2f}"}),
                     width="stretch")
        st.caption(f"Position changes: {int(curve['trade'].sum())}. Holds the stock after an 'up' prediction, "
                   f"otherwise cash. Includes a {cost:.2%} cost per trade; ignores taxes and price slippage.")

with method:
    st.markdown(f"""
1. **Clean:** sort dates, remove duplicates and invalid prices, and fill short gaps using past values only.
2. **Build inputs:** {len(result.importance)} indicators, including returns, moving averages, RSI, MACD, volatility and volume.
3. **Split by time:** train on the oldest 80% ({result.train_rows} days) and test on the newest 20% ({len(result.test)} days). Rows are never shuffled.
4. **Compare models:** Logistic Regression, Random Forest and XGBoost, using walk-forward validation on the training period only.
5. **Test once:** score the chosen model on unseen days and compare it with {"assuming today's trend continues" if is_trend else "always guessing the usual direction"}.
6. **Predict:** retrain on all known outcomes and predict {when}.

**Why isn't accuracy 90%?** Daily price direction is close to random. Honest tests usually land near 50–55%.
Much higher numbers often mean that future data has leaked into training.
""")
