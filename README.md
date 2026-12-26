# Stock Price Movement and Risk Predictor

**Live demo:** https://nse-stock-risk-predictor.streamlit.app ([risk ranking page](https://nse-stock-risk-predictor.streamlit.app/Risk_ranking))

Two questions about stocks, tested on data the models never saw:

| Question | Accuracy | Simple rule | Guessing |
|---|---|---|---|
| **Risk:** will this stock swing more than most over the next 20 trading days? | **74.8%** | 68.7% | 50.1% |
| **Direction:** will the price go up or down the next day? (average of 4 stocks) | 52.8% | | 50.6% |

How much a stock moves can be predicted fairly well. Which way it moves is close to random.

A Python web app that predicts whether a stock will close higher or lower over the next 1 or 5 trading days, and shows how reliable that prediction has been on data the model never saw. It can also predict the short-term trend: whether the price will be above or below its 50-day average.

![Dashboard](screenshots/overview.png)

## Features

- Live daily prices from Yahoo Finance (NSE, BSE and US symbols), your own CSV, or offline samples
- 15 technical indicators, including returns, moving averages, RSI, MACD, Bollinger position, volatility and volume
- Logistic Regression, Random Forest and XGBoost, compared with walk-forward cross-validation
- Accuracy, precision, recall, F1, ROC-AUC, a confusion matrix and a comparison with a simple baseline
- Accuracy at different confidence levels
- Trading simulation with costs, compared with buy and hold
- Runs on your local network, so phones and laptops on the same Wi-Fi can open it

## Run it

Needs Python 3.11 or newer.

**Windows:** double-click `start_windows.bat`
**Mac or Linux:** run `./start_mac_linux.sh`

Or do it by hand:

```bash
pip install -r requirements.txt
python run.py
```

The terminal prints two addresses: one for this computer, and one for other devices on the same Wi-Fi. Use `python run.py --local` to keep it on this computer only. The app has no login, so share it only on a network you trust.

If another device cannot connect, allow Python through the firewall for private networks. College and public Wi-Fi often block devices from reaching each other; a phone hotspot usually works.

## Risk results

About 500 large US companies, trained on 2013 to 2016 and tested on January 2017 to January 2018.

| Test | Accuracy | Precision | Recall |
|---|---|---|---|
| All companies | 74.8% | 75.0% | 74.3% |
| Companies hidden from training | 76.8% | 78.7% | 76.7% |
| Only when the model is fairly sure (65% of predictions) | 83.6% | 85.9% | 81.8% |
| Simple rule: last month's high-swing stocks stay that way | 68.7% | 68.6% | 68.7% |

Monthly accuracy ranged from 69.8% to 78.0%. The model is a logistic regression on nine rankings, such as how much a stock has moved compared with the others over the past 5, 20, 60 and 120 days. The model type and question were chosen using 2016 data, before the test period was used.

Run it again with `python -m predictor.risk`. The app shows the results on its **Risk ranking** page.

## Direction results

Next-day direction on the bundled samples (daily prices, 2013 to 2018). The test period is the most recent 242 days.

| Stock | Model chosen | Test accuracy | Baseline | ROC-AUC |
|---|---|---|---|---|
| AAPL | Logistic Regression | 55.4% | 51.7% | 0.545 |
| JPM | XGBoost | 50.8% | 50.4% | 0.493 |
| KO | Logistic Regression | 47.1% | 44.2% | 0.482 |
| MSFT | Logistic Regression | 57.9% | 56.2% | 0.566 |

The baseline always predicts the direction that was more common in training. No stock shows a statistically clear improvement over it. This is expected: daily price direction is close to random, and an honest evaluation should show that.

### Trend mode

Will the close 5 trading days ahead be above its 50-day average? Tested on the most recent 241 days.

| Stock | Model chosen | Test accuracy | Baseline | ROC-AUC |
|---|---|---|---|---|
| AAPL | Logistic Regression | 87.1% | 85.5% | 0.908 |
| JPM | Logistic Regression | 84.2% | 87.6% | 0.928 |
| KO | Logistic Regression | 72.6% | 78.0% | 0.773 |
| MSFT | Logistic Regression | 95.9% | 94.2% | 0.728 |

Accuracy is much higher here because trends tend to persist. The baseline simply assumes that today's trend continues, and the model performs about the same as that rule. This is trend prediction, not price direction prediction.

## How it avoids misleading results

- **Split by time:** the model trains on the oldest 80% and is tested on the newest 20%. Rows are never shuffled.
- **Gap between training and test:** training labels cannot depend on test-period prices.
- **Past-only features:** an automated test changes future prices and checks that earlier features stay the same.
- **Model choice before testing:** the model is selected using the training period only.
- **Next-day trading:** the simulation earns returns only after a prediction is made.

## Project structure

```
app.py                  Streamlit dashboard
run.py                  Starts the app on the local network
predictor/data.py       Loading and cleaning prices
predictor/features.py   Indicators and target
predictor/model.py      Training, validation and evaluation
predictor/backtest.py   Trading simulation
predictor/risk.py       Risk model for about 500 stocks
pages/                  Risk ranking page
tests/                  Automated tests (run: python -m pytest)
data/sample/            Offline sample prices
```

## Limitations

It uses daily prices and volume only, with no news, earnings or market-wide data. The simulation ignores taxes and slippage. The risk data covers one fairly calm year and only companies that were in the index when the data was collected. The prices come from the public [Plotly datasets](https://github.com/plotly/datasets) repository.

This is a learning project, not investment advice.
