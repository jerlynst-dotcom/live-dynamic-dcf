# Live Dynamic DCF

An interactive equity valuation app. Pick a stock, adjust the assumptions, and the discounted cash flow (DCF) model, sensitivity tables and peer comparison update instantly using live market data.

**Live app:** https://live-dynamic-dcf-7zbhl8bubrk55wqosk4o2q.streamlit.app/

<a href="https://live-dynamic-dcf-7zbhl8bubrk55wqosk4o2q.streamlit.app/"><img width="947" height="347" alt="App screenshot" src="https://github.com/user-attachments/assets/7ee08c92-7293-444d-a692-8760ee939bd0" /></a>

## What it does


- **Values a company from its cash flows.** Builds five years of unlevered free cash flow (EBIT after tax, plus D&A, minus CapEx and working capital), adds a Gordon-growth terminal value, discounts with the mid-year convention, and bridges enterprise value to a value per share.
- **Builds the discount rate.** WACC comes from CAPM: risk-free rate (live 10-year US Treasury yield for USD companies), Yahoo beta, equity risk premium, after-tax cost of debt and market-value weights. It can also be entered by hand.
- **Handles banks differently.** A bank's deposits and debt are its raw material, so a standard DCF does not work. Banks are valued with an excess return (residual income) model, cross-checked against a dividend discount model.
- **Shows how fragile the answer is.** Two sensitivity heatmaps (WACC vs terminal growth, revenue growth vs EBIT margin) and terminal-value sanity checks (implied exit multiple, terminal value as a share of EV).
- **Cross-checks against the market.** Peer multiples (EV/EBITDA and EV/Revenue, or P/B and P/E for banks) and a football-field chart that compares every method with the live share price.
- **Gives a view, not just a number.** Bull, base and bear cases with written drivers and risks for Apple, NVIDIA, Microsoft, DBS and Grab.

## Data

Prices and financial statements come from Yahoo Finance through `yfinance`. Live data is only used if every field passes sanity checks; otherwise the app falls back to figures taken from each company's latest annual filing and labels them clearly. When a stock trades in a different currency from its financial reports, the price is converted at the live exchange rate before any upside is shown.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations

- D&A is held at a constant share of revenue, and tax and working capital use simple assumptions.
- The valuation date is the latest fiscal year-end, with no stub-period adjustment.
- Yahoo's beta is a noisy five-year regression, debt is taken at book value, and Yahoo's definitions of cash and debt differ from the filings.
- Peer multiples are trailing figures applied to fiscal-year metrics, so the timing does not match exactly.
- The cached filing figures go out of date after each annual report and need updating by hand.

*This is strictly an educational project, not an investment advice.*
