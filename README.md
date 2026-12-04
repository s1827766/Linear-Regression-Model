# Daily Alpaca Paper-Trading Bot

This project downloads daily stock bars, trains an ordinary multiple linear regression model, and submits **paper-only** Alpaca orders.

## Universe

`SPY QQQ AAPL AMZN NVDA GOOGL DIS MSFT WMT`

## Strategy settings

- Target: next available session open-to-close return (aligned with orders queued for the next market open).
- Model: `sklearn.linear_model.LinearRegression()`.
- Preprocessing: `StandardScaler`, fitted only on the training split.
- Buy signal: predicted next-session open-to-close return above `+0.020%`.
- Sell signal: predicted next-session open-to-close return at or below `-0.020%` for an existing long position.
- Maximum positions: 5.
- Maximum allocation: 5% of account equity per position; 25% total planned exposure.
- Trading mode: Alpaca paper account only (`paper=True` is hard-coded).
- Data: five years of adjusted daily bars from Alpaca's IEX feed.

These thresholds are initial experimental settings, not optimized or evidence of profitability. The model may not outperform a zero-return baseline. Review the evaluation output and paper results before considering any change in risk.

## Local setup (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:API_KEY = "YOUR_ALPACA_PAPER_KEY"
$env:SECRET_KEY = "YOUR_ALPACA_PAPER_SECRET"
python collect_data.py
python linear_regression.py
python train_model.py
python trade.py
```

Use **paper** API credentials from Alpaca. Do not put keys in source files or commit them.

## GitHub Actions setup

1. Push these files to your repository, preserving `.github/workflows/main.yml`.
2. In GitHub, open **Settings → Secrets and variables → Actions**.
3. Add repository secrets named `API_KEY` and `SECRET_KEY`, using your Alpaca **paper** credentials.
4. Run **Actions → Daily Alpaca Paper Trading → Run workflow** once to test.
5. Inspect the run logs and download the `daily-paper-trading-results` artifact.

The workflow downloads the five-year data history every run, so it does not depend on a SQLite database committed to GitHub. It uses IEX feed; Alpaca documents IEX as its no-subscription stock feed, while SIP is consolidated market data and requires an appropriate subscription.

## Important operating notes

- The scheduled workflow runs at 22:30 UTC on weekdays. That is after the US regular close, but the UTC schedule corresponds to 5:30 PM Eastern during standard time and 6:30 PM Eastern during daylight time. GitHub scheduled workflows can be delayed, and holidays have no session bar.
- Alpaca queues regular-hours `DAY` orders submitted after 4:00 PM Eastern for the next trading day. Orders are not guaranteed to fill.
- The daily bars are split/dividend adjusted for model consistency. The latest adjusted close is used for a rough sizing reference; the order itself is a market order and its fill price can differ.
- The script is long-only: it sells held positions but does not open short positions.
- The strategy does not implement stop-losses, tax handling, or portfolio-wide risk controls beyond the stated position caps.
- Keep paper trading. This is an experimental software project, not a validated profitable strategy.
