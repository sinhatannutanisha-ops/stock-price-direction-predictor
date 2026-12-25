"""Shows the saved test results of predictor/risk.py. Nothing is trained here."""
import json

import pandas as pd
import streamlit as st

from predictor.risk import FOLDER

st.set_page_config(page_title="Risk ranking", page_icon="📈")
st.title("Which stocks will swing more than most?")
st.write("For each of about 500 large US companies, the model predicts whether the price will swing more than the middle "
         "stock over the next 20 trading days. It says nothing about whether the price goes up or down.")

results = json.loads((FOLDER / "results.json").read_text())
model, simple = results["model"], results["simple_rule"]
a, b, c = st.columns(3)
a.metric("Model accuracy", f"{model['accuracy']:.1%}")
b.metric("Simple rule", f"{simple['accuracy']:.1%}", help="Assumes that last month's high-swing stocks stay that way.")
c.metric("Guessing", f"{results['always_guess_common_answer']:.1%}")
st.caption(f"Tested on {results['test_from']} to {results['test_to']}, a period the model never saw in training.")

saved = pd.read_csv(FOLDER / "monthly_predictions.csv", keep_default_na=False)
st.subheader("Look at one company")
names = sorted(saved["Name"].unique())
name = st.selectbox("Stock symbol", names, index=names.index("AAPL"))
one = saved[saved["Name"] == name]
words = {True: "More than most", False: "Less than most"}
predicted, actual = one["probability"].astype(float) >= 0.5, one["actual"].astype(int) == 1
st.dataframe(pd.DataFrame({
    "Predicted on": one["date"], "Chance of a big swing": one["probability"].astype(float).map("{:.0%}".format),
    "Prediction": predicted.map(words), "What happened": actual.map(words),
    "Correct": (predicted == actual).map({True: "✓", False: "✗"}),
}), hide_index=True)
st.caption("Built for learning; not investment advice.")
