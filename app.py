"""
Live Dynamic DCF & AI Valuation Copilot  -  Final (Project 1)
==============================================================
Run:   pip install -r requirements.txt
       streamlit run app.py

Features
  0. Bull / Base / Bear thesis cards for AAPL, NVDA, MSFT, D05.SI, GRAB (static commentary,
     scenario values computed by the same deterministic functions) + a methodology expander.
  1. Mid-year discounting (t = 0.5 ... 4.5); Gordon terminal value discounted at t = 4.5.
  2. Terminal-year normalization: CapEx fades to 1.10x D&A over Years 3-5 and in the
     terminal year; sanity cards (implied exit EV/EBITDA, TV % of EV).
  3. Banks / insurers: no FCFF. Excess Return (residual income) model with a DDM
     cross-check, driven by book value, ROE, payout ratio and cost of equity.
  4. 5x5 sensitivity heatmap (WACC or Ke vs terminal growth) with WACC <= g guardrails.
  5. yfinance mapping fixes: Operating Income before Yahoo's EBIT, abs() on CapEx and D&A,
     and sanity checks on live data before it is trusted.
  6. Cached AAPL baseline moved to FY2026 (Apple's latest annual filing).

All money figures are in millions of the reporting currency; shares are in millions.
"""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# ----------------------------------------------------------------------------
# 1. CACHED FILING BASELINE
#    Units: millions of reporting currency; shares in millions; CapEx positive.
#    Fallback for when Yahoo rate-limits or omits a field. These age: re-check them
#    after each new annual filing.
# ----------------------------------------------------------------------------
FIELDS = ["revenue", "ebit", "da", "capex", "cash", "debt", "shares"]
FIELD_LABELS = {
    "revenue": "Revenue",
    "ebit": "EBIT (operating income)",
    "da": "D&A",
    "capex": "CapEx",
    "cash": "Cash & investments",
    "debt": "Total debt",
    "shares": "Diluted shares (m)",
}

FALLBACK: dict[str, dict] = {
    "AAPL": {
        "name": "Apple Inc.",
        "currency": "USD",
        "period": "FY2026 (year ended 26 Sep 2026)",
        "source": "Apple FY2026 Q4 consolidated financial statements / Form 10-K FY2026",
        "is_financial": False,
        "revenue": 478_834,
        "ebit": 158_063,
        "da": 13_423,
        "capex": 9_041,
        "cash": 136_935,  # cash 36,305 + current securities 20,417 + non-current securities 80,213
        "debt": 80_111,   # commercial paper 1,997 + term debt 9,906 current + 68,208 non-current
        "shares": 14_720,  # FY2026 weighted-average diluted (14,720,306 thousand)
        "notes": [
            "Cash includes ~$80bn of non-current marketable securities; Yahoo's cash line usually excludes them.",
            "Debt = commercial paper + term debt (no lease liabilities).",
            "FY2026 CapEx (9.0bn) is below D&A (13.4bn): the model's CapEx fade will lift it toward 1.10x D&A.",
        ],
    },
    "NVDA": {
        "name": "NVIDIA Corporation",
        "currency": "USD",
        "period": "FY2026 (year ended 25 Jan 2026)",
        "source": "NVIDIA Form 10-K FY2026 (latest completed fiscal year)",
        "is_financial": False,
        "revenue": 215_938,
        "ebit": 130_387,
        "da": 2_843,
        "capex": 6_042,   # purchases related to property, equipment and intangibles
        "cash": 62_556,   # cash 10,605 + marketable securities 51,951
        "debt": 8_468,    # short-term 999 + long-term 7,469
        "shares": 24_514,  # FY2026 weighted-average diluted
        "notes": [
            "Marketable securities include ~12.9bn of marketable equity securities, not just debt securities.",
            "Operating income (130.4bn) excludes ~9bn of equity-investment gains that sit in Yahoo's 'EBIT' row.",
            "FY2026 EBIT margin is ~60%, above the 55% slider cap.",
        ],
    },
    "MSFT": {
        "name": "Microsoft Corporation",
        "currency": "USD",
        "period": "FY2026 (year ended 30 Jun 2026)",
        "source": "Microsoft FY2026 Q4 release / 10-K; balance sheet from the Sep-2026 10-Q comparative column",
        "is_financial": False,
        "revenue": 331_800,  # press release gives $331.8bn (rounded)
        "ebit": 155_200,     # $155.2bn (rounded)
        "da": 39_000,        # rounded, third-party aggregator - re-check against the 10-K cash-flow statement
        "capex": 115_950,    # cash paid for property and equipment, as reported in press coverage
        "cash": 76_843,      # cash 20,935 + short-term investments 55,908
        "debt": 40_294,      # current portion 9,227 + long-term 31,067 (excludes leases)
        "shares": 7_451,     # derived: net income 133,749 / diluted EPS 17.95
        "notes": [
            "Revenue and EBIT are rounded to $0.1bn; D&A and CapEx are from secondary sources - verify in the 10-K.",
            "Diluted shares are derived (net income / diluted EPS), not read from a share-count line.",
            "CapEx is ~35% of revenue vs D&A ~12%: the model fades CapEx to 1.10x D&A by Year 5.",
        ],
    },
    "GRAB": {
        "name": "Grab Holdings Limited",
        "currency": "USD",
        "period": "FY2025 (year ended 31 Dec 2025)",
        "source": "Grab Q4/FY2025 results release (6-K)",
        "is_financial": False,
        "revenue": 3_370,
        "ebit": 65,        # IFRS operating profit
        "da": 177,
        "capex": 123,      # secondary source - verify in the 20-F
        "cash": 7_400,     # gross cash liquidity (includes deposits, securities, restricted cash)
        "debt": 2_053,     # loans and borrowings incl. $1.5bn convertible notes
        "shares": 4_430,   # Q4-2025 weighted diluted (secondary source); full-year figure not confirmed
        "notes": [
            "Gross cash liquidity includes cash backing customer deposits at its digital bank - not all of it is free cash.",
            "Convertible notes sit in debt AND inflate diluted shares: that double-counts claims.",
            "CapEx and diluted shares are from secondary sources - verify in the 20-F.",
        ],
    },
    "D05.SI": {
        "name": "DBS Group Holdings Ltd",
        "currency": "SGD",
        "period": "FY2025 (year ended 31 Dec 2025)",
        "source": "DBS FY2025 annual report / 4Q25 performance summary",
        "is_financial": True,
        "bank": {"bvps": 24.29, "roe": 16.2, "payout": 79.0, "terminal_roe": 12.0},
        "bank_metrics": {
            "Total income": "S$22.9bn",
            "Profit before tax": "S$13.1bn",
            "Net profit": "S$10.9bn",
            "Return on equity": "16.2%",
            "Book value / share": "S$24.29",
            "Dividend / share": "S$3.06",
        },
        "notes": [
            "Payout 79% = total dividends S$8,681m / net profit S$10,934m. Total DPS S$3.06 includes S$0.60 of capital return dividends.",
            "Shareholders' funds S$68,867m; 2,838m shares. Net profit S$10.93bn (S$11.03bn before a S$100m one-off CSR commitment).",
            "Years 1-5 use the reported 16.2% ROE; the terminal ROE defaults to 12% (competition compresses excess returns), with Ke 9%.",
        ],
    },
}

QUICK_TICKERS = ["AAPL", "NVDA", "MSFT", "D05.SI", "GRAB"]
TERMINAL_CAPEX_MULT_DEFAULT = 1.10

# ----------------------------------------------------------------------------
# 2. LIVE DATA (yfinance) - field mapping and sign handling
#    Yahoo returns RAW units (not millions). CapEx is NEGATIVE in Yahoo's cash-flow
#    statement -> abs(). 'Operating Income' is tried BEFORE 'EBIT' because Yahoo's
#    EBIT row = pre-tax income + interest expense, which includes non-operating gains.
# ----------------------------------------------------------------------------
_ROW_CANDIDATES = {
    "revenue": ("inc", ["Total Revenue", "Operating Revenue"]),
    "ebit": ("inc", ["Operating Income", "EBIT"]),
    "da": ("cf", ["Depreciation And Amortization", "Depreciation Amortization Depletion",
                  "Reconciled Depreciation"]),
    "capex": ("cf", ["Capital Expenditure", "Purchase Of PPE"]),
    "cash": ("bs", ["Cash Cash Equivalents And Short Term Investments",
                    "Cash And Cash Equivalents"]),
    "debt": ("bs", ["Total Debt"]),
    "shares": ("inc", ["Diluted Average Shares"]),
}
_ABS_FIELDS = ("capex", "da")  # sign-normalised to positive


def _latest(df: pd.DataFrame | None, labels: list[str]):
    """Most recent non-null value for the first matching row label, plus its date."""
    if df is None or df.empty:
        return None, None
    df = df.sort_index(axis=1, ascending=False)  # newest column first
    for label in labels:
        if label in df.index:
            s = df.loc[label].dropna()
            if not s.empty:
                return float(s.iloc[0]), s.index[0]
    return None, None


def _safe(getter):
    try:
        return getter()
    except Exception:
        return None


@st.cache_data(ttl=900, show_spinner=False)
def fetch_live(ticker: str) -> dict:
    """Pull price + latest annual statements. Never raises; missing items stay None."""
    out = {"price": None, "currency": None, "name": None, "industry": None,
           "fields": {}, "period_end": None, "bvps": None, "roe": None, "payout": None}
    try:
        tk = yf.Ticker(ticker)
    except Exception:
        return out

    info = _safe(lambda: tk.info) or {}
    price = _safe(lambda: tk.fast_info["last_price"])
    if not price or (isinstance(price, float) and math.isnan(price)):
        price = info.get("currentPrice") or info.get("regularMarketPrice")
    out["price"] = float(price) if price and price > 0 else None
    out["currency"] = info.get("financialCurrency") or info.get("currency")
    out["name"] = info.get("longName") or info.get("shortName")
    out["industry"] = info.get("industry") or ""
    out["bvps"] = info.get("bookValue")        # per share
    out["roe"] = info.get("returnOnEquity")    # fraction
    out["payout"] = info.get("payoutRatio")    # fraction

    frames = {
        "inc": _safe(lambda: tk.income_stmt),
        "cf": _safe(lambda: tk.cashflow),
        "bs": _safe(lambda: tk.balance_sheet),
    }
    for field, (frame, labels) in _ROW_CANDIDATES.items():
        val, date = _latest(frames[frame], labels)
        if val is None:
            continue
        if field in _ABS_FIELDS:
            val = abs(val)
        out["fields"][field] = val / 1e6  # raw units -> millions
        if field == "revenue":
            out["period_end"] = str(date)[:10]
    return out


def validate_inputs(d: dict) -> list[str]:
    """Sanity checks on a full set of 7 inputs; returns a list of problems (empty = OK)."""
    problems = []
    for f in FIELDS:
        v = d.get(f)
        if v is None or not math.isfinite(v):
            problems.append(f"{FIELD_LABELS[f]} missing")
    if problems:
        return problems
    if d["revenue"] <= 0:
        problems.append("revenue <= 0")
    if d["shares"] <= 0:
        problems.append("shares <= 0")
    if d["da"] <= 0:
        problems.append("D&A <= 0")
    if d["capex"] < 0 or d["capex"] > d["revenue"]:
        problems.append("CapEx outside 0-100% of revenue")
    if d["revenue"] > 0 and abs(d["ebit"] / d["revenue"]) > 1:
        problems.append("EBIT margin beyond +/-100%")
    if d["cash"] < 0 or d["debt"] < 0:
        problems.append("negative cash or debt")
    return problems


def resolve_data(ticker: str):
    """
    Returns (data, status, live, base, problems).
    Rule: use Yahoo only if all 7 fields came back AND pass sanity checks (so periods are
    never mixed); otherwise use the complete cached baseline; otherwise report what failed.
    """
    live = fetch_live(ticker)
    base = FALLBACK.get(ticker)
    live_data = {f: live["fields"].get(f) for f in FIELDS}
    problems = validate_inputs(live_data)
    if not problems:
        return live_data, "live", live, base, []
    if base and not base.get("is_financial"):
        return {f: base[f] for f in FIELDS}, "cached", live, base, problems
    return live_data, "incomplete", live, base, problems


# ----------------------------------------------------------------------------
# 3. VALUATION ENGINE  (pure functions - no Streamlit calls)
# ----------------------------------------------------------------------------
def project_ufcf(base: dict, growth: float, target_margin: float, tax_rate: float,
                 nwc_pct: float, terminal_capex_mult: float, terminal_growth: float,
                 years: int = 5):
    """
    5-year UFCF build plus a normalized terminal-year column.

      Revenue_t = Revenue_{t-1} * (1 + g)
      EBIT_t    = Revenue_t * margin_t     (margin moves linearly from base-year margin to target)
      NOPAT_t   = EBIT_t - tax * max(EBIT_t, 0)
      D&A_t     = Revenue_t * base-year D&A %
      CapEx_t   = D&A_t * k_t   where k = base-year CapEx/D&A in Years 1-2, then fades
                  linearly to the terminal multiple (default 1.10x) by Year 5
      dNWC_t    = nwc_pct * (Revenue_t - Revenue_{t-1})
      UFCF_t    = NOPAT_t + D&A_t - CapEx_t - dNWC_t

    Terminal year (Year 5 grown at terminal_growth): same margin as Year 5, CapEx = terminal
    multiple x D&A. Returns (rows, terminal_row).
    """
    rev0 = base["revenue"]
    m0 = base["ebit"] / rev0
    da_pct = base["da"] / rev0
    k0 = abs(base["capex"]) / base["da"] if base["da"] > 0 else terminal_capex_mult

    rows, prev_rev = [], rev0
    for t in range(1, years + 1):
        rev = prev_rev * (1 + growth)
        margin = m0 + (target_margin - m0) * t / years
        ebit = rev * margin
        nopat = ebit - tax_rate * max(ebit, 0.0)
        da = rev * da_pct
        k = k0 if t <= 2 else k0 + (terminal_capex_mult - k0) * (t - 2) / (years - 2)
        capex = da * k
        d_nwc = nwc_pct * (rev - prev_rev)
        ufcf = nopat + da - capex - d_nwc
        rows.append({"year": t, "revenue": rev, "growth": growth, "ebit": ebit, "margin": margin,
                     "nopat": nopat, "da": da, "capex": capex, "d_nwc": d_nwc, "ufcf": ufcf})
        prev_rev = rev

    last = rows[-1]
    rev_t = last["revenue"] * (1 + terminal_growth)
    ebit_t = rev_t * last["margin"]
    nopat_t = ebit_t - tax_rate * max(ebit_t, 0.0)
    da_t = rev_t * da_pct
    capex_t = da_t * terminal_capex_mult
    d_nwc_t = nwc_pct * (rev_t - last["revenue"])
    terminal = {"year": "T", "revenue": rev_t, "growth": terminal_growth, "ebit": ebit_t,
                "margin": last["margin"], "nopat": nopat_t, "da": da_t, "capex": capex_t,
                "d_nwc": d_nwc_t, "ufcf": nopat_t + da_t - capex_t - d_nwc_t}
    return rows, terminal


def dcf_equity_value(ufcf: list[float], terminal_ufcf: float, wacc: float, terminal_growth: float,
                     cash: float, debt: float, diluted_shares: float, final_ebitda: float) -> dict:
    """
    Mid-year discounting and the Enterprise -> Equity bridge.

      PV(UFCF_t) = UFCF_t / (1 + WACC)^(t - 0.5)                t = 1..N
      TV         = UFCF_terminal / (WACC - g)    value of flows arriving at t = N+0.5, N+1.5, ...
                   i.e. a value AS OF t = N - 0.5 (= 4.5), so it is discounted at (1+WACC)^(N-0.5)
                   (an exit-multiple TV is a value at t = N and would be discounted at N = 5.0)
      EV         = sum PV(UFCF) + PV(TV)
      Equity     = EV + cash - debt
      Per share  = Equity / diluted shares

    Implied exit multiple = TV rolled forward half a year to t = N, divided by Year-N EBITDA,
    so it is comparable with an exit multiple applied at the end of Year 5.
    """
    if wacc <= terminal_growth:
        raise ValueError("WACC must be greater than terminal growth.")
    n = len(ufcf)
    periods = [t - 0.5 for t in range(1, n + 1)]
    pv_ufcf = [cf / (1 + wacc) ** p for cf, p in zip(ufcf, periods)]
    terminal_value = terminal_ufcf / (wacc - terminal_growth)
    tv_period = n - 0.5
    pv_terminal = terminal_value / (1 + wacc) ** tv_period
    enterprise_value = sum(pv_ufcf) + pv_terminal
    equity_value = enterprise_value + cash - debt
    tv_at_n = terminal_value * (1 + wacc) ** 0.5
    return {
        "periods": periods,
        "pv_ufcf": pv_ufcf,
        "sum_pv_ufcf": sum(pv_ufcf),
        "terminal_value": terminal_value,
        "tv_period": tv_period,
        "pv_terminal": pv_terminal,
        "enterprise_value": enterprise_value,
        "cash": cash,
        "debt": debt,
        "equity_value": equity_value,
        "per_share": equity_value / diluted_shares,
        "tv_share_of_ev": pv_terminal / enterprise_value if enterprise_value else float("nan"),
        "implied_exit_multiple": tv_at_n / final_ebitda if final_ebitda > 0 else float("nan"),
    }


def run_dcf(base: dict, growth: float, margin: float, tax: float, nwc: float,
            terminal_capex_mult: float, wacc: float, terminal_growth: float):
    """One full valuation: (rows, terminal_row, result). Terminal UFCF depends on g, so it is rebuilt each call."""
    rows, term = project_ufcf(base, growth, margin, tax, nwc, terminal_capex_mult, terminal_growth)
    last = rows[-1]
    res = dcf_equity_value([r["ufcf"] for r in rows], term["ufcf"], wacc, terminal_growth,
                           base["cash"], base["debt"], base["shares"], last["ebit"] + last["da"])
    return rows, term, res


def excess_return_model(bvps: float, roe: float, payout: float, ke: float, terminal_growth: float,
                        terminal_roe: float, years: int = 5) -> dict:
    """
    Excess Return (residual income) model with a DDM cross-check, per share, clean-surplus.

      Earnings_t   = ROE * BV_{t-1}
      Dividends_t  = payout * Earnings_t
      BV_t         = BV_{t-1} + Earnings_t - Dividends_t
      Residual_t   = (ROE - Ke) * BV_{t-1}
      Terminal (after Year N): ROE_T, growth g
          TV_RI  = (ROE_T - Ke) * BV_N / (Ke - g)                       [value at t = N]
          D_{N+1} = BV_N * (ROE_T - g)   (payout_T = 1 - g / ROE_T)
          TV_DDM = D_{N+1} / (Ke - g)
      Excess return value = BV_0 + sum PV(Residual_t) + PV(TV_RI)
      DDM value           = sum PV(Dividends_t) + PV(TV_DDM)

    With clean-surplus accounting the two are algebraically identical, so any gap is a bug.
    """
    if ke <= terminal_growth:
        raise ValueError("Cost of equity must be greater than terminal growth.")
    if terminal_roe <= terminal_growth:
        raise ValueError("Terminal ROE must be greater than terminal growth.")
    bv, rows = bvps, []
    for t in range(1, years + 1):
        earn = roe * bv
        div = payout * earn
        ri = (roe - ke) * bv
        close = bv + earn - div
        df = (1 + ke) ** -t
        rows.append({"year": t, "open_bv": bv, "earnings": earn, "dividends": div, "close_bv": close,
                     "residual": ri, "pv_residual": ri * df, "pv_dividend": div * df, "df": df})
        bv = close
    df_n = (1 + ke) ** -years
    tv_ri = (terminal_roe - ke) * bv / (ke - terminal_growth)
    tv_ddm = bv * (terminal_roe - terminal_growth) / (ke - terminal_growth)
    sum_pv_ri = sum(r["pv_residual"] for r in rows)
    er_value = bvps + sum_pv_ri + tv_ri * df_n
    ddm_value = sum(r["pv_dividend"] for r in rows) + tv_ddm * df_n
    return {"rows": rows, "bv0": bvps, "sum_pv_residual": sum_pv_ri, "tv_ri": tv_ri,
            "pv_tv_ri": tv_ri * df_n, "er_value": er_value, "ddm_value": ddm_value,
            "terminal_payout": 1 - terminal_growth / terminal_roe,
            "implied_pb": er_value / bvps if bvps else float("nan"),
            "tv_share_of_value": tv_ri * df_n / er_value if er_value else float("nan")}


RATE_STEPS = (-0.010, -0.005, 0.0, 0.005, 0.010)
G_STEPS = (-0.005, -0.0025, 0.0, 0.0025, 0.005)


def sensitivity_grid(value_fn, base_rate: float, base_g: float,
                     rate_steps=RATE_STEPS, g_steps=G_STEPS) -> dict:
    """5x5 grid of value_fn(rate, g). Cells with rate <= g (or where value_fn fails) are None."""
    rates = [base_rate + s for s in rate_steps]
    gs = [base_g + s for s in g_steps]
    grid, invalid = [], 0
    for r in rates:
        row = []
        for g in gs:
            if r <= g:
                row.append(None)
                invalid += 1
                continue
            try:
                row.append(value_fn(r, g))
            except ValueError:
                row.append(None)
                invalid += 1
        grid.append(row)
    return {"rates": rates, "gs": gs, "grid": grid, "invalid": invalid}


# ----------------------------------------------------------------------------
# 4. UI HELPERS
# ----------------------------------------------------------------------------
def fmt_m(x: float) -> str:
    return f"({abs(x):,.0f})" if x < 0 else f"{x:,.0f}"


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def fmt_ps(x: float) -> str:
    return f"({abs(x):,.2f})" if x < 0 else f"{x:,.2f}"


def _set_ticker(t: str):
    st.session_state.ticker = t.strip().upper()


def _custom_changed():
    v = st.session_state.get("custom_input", "").strip().upper()
    if v:
        st.session_state.ticker = v


def status_badge(kind: str, text: str, detail: str):
    colors = {"live": "#1b9e4b", "cached": "#d9822b", "bad": "#c0392b"}
    st.markdown(
        f"<div style='display:inline-block;padding:6px 14px;border-radius:6px;"
        f"background:{colors[kind]};color:white;font-weight:600'>{text}</div>"
        f"<span style='margin-left:12px;color:#888'>{detail}</span>",
        unsafe_allow_html=True,
    )


def ufcf_table(rows: list[dict], term: dict, res: dict, wacc: float) -> pd.DataFrame:
    allr = rows + [term]
    cols = [f"Year {r['year']}" for r in rows] + ["Terminal (normalized)"]
    n = len(rows)
    data = {
        "Revenue": [fmt_m(r["revenue"]) for r in allr],
        "   growth %": [fmt_pct(r["growth"]) for r in allr],
        "EBIT": [fmt_m(r["ebit"]) for r in allr],
        "   EBIT margin %": [fmt_pct(r["margin"]) for r in allr],
        "NOPAT = EBIT x (1 - tax)": [fmt_m(r["nopat"]) for r in allr],
        "+ D&A": [fmt_m(r["da"]) for r in allr],
        "- CapEx": [fmt_m(-r["capex"]) for r in allr],
        "   CapEx / D&A": [f"{r['capex'] / r['da']:.2f}x" for r in allr],
        "- Change in NWC": [fmt_m(-r["d_nwc"]) for r in allr],
        "Unlevered FCF": [fmt_m(r["ufcf"]) for r in allr],
        "Discount period t (mid-year)": [f"{p:.1f}" for p in res["periods"]] + [f"TV at {res['tv_period']:.1f}"],
        "Discount factor": [f"{1 / (1 + wacc) ** p:.4f}" for p in res["periods"]] + ["-"],
        "PV of UFCF": [fmt_m(p) for p in res["pv_ufcf"]] + ["-"],
    }
    assert all(len(v) == n + 1 for v in data.values())
    return pd.DataFrame(data, index=cols).T


def bridge_chart(res: dict, currency: str) -> go.Figure:
    fig = go.Figure(go.Waterfall(
        x=["PV of UFCF (Y1-5)", "PV of terminal value", "Enterprise value",
           "+ Cash & investments", "- Debt", "Equity value"],
        measure=["relative", "relative", "total", "relative", "relative", "total"],
        y=[res["sum_pv_ufcf"], res["pv_terminal"], 0, res["cash"], -res["debt"], 0],
        text=[fmt_m(res["sum_pv_ufcf"]), fmt_m(res["pv_terminal"]), fmt_m(res["enterprise_value"]),
              fmt_m(res["cash"]), fmt_m(-res["debt"]), fmt_m(res["equity_value"])],
        textposition="outside",
        connector={"line": {"color": "#999"}},
    ))
    fig.update_layout(title=f"Enterprise value to equity value ({currency} millions)",
                      showlegend=False, height=420, margin=dict(t=60, b=20))
    return fig


def heatmap_figure(sens: dict, price: float | None, rate_name: str, base_rate: float,
                   base_g: float, currency: str) -> go.Figure:
    """Cells are implied share prices; green when above the live price, red when below."""
    rates, gs, grid = sens["rates"], sens["gs"], sens["grid"]
    z, text = [], []
    for row in grid:
        zr, tr = [], []
        for v in row:
            if v is None:
                zr.append(None)
                tr.append("n/a")
            else:
                zr.append((v / price - 1) if price else 0.0)
                tr.append(f"{v:,.2f}")
        z.append(zr)
        text.append(tr)
    flat = [abs(v) for r in z for v in r if v is not None]
    m = max(flat) if flat and max(flat) > 0 else 0.1
    x_lab = [f"{g * 100:.2f}%" + (" (base)" if abs(g - base_g) < 1e-9 else "") for g in gs]
    y_lab = [f"{r * 100:.2f}%" + (" (base)" if abs(r - base_rate) < 1e-9 else "") for r in rates]
    scale = [[0, "#c0392b"], [0.5, "#f3f3f3"], [1, "#1b9e4b"]] if price else [[0, "#e0e0e0"], [1, "#e0e0e0"]]
    fig = go.Figure(go.Heatmap(
        z=z, x=x_lab, y=y_lab, text=text, texttemplate="%{text}",
        colorscale=scale, zmin=-m, zmax=m, zmid=0, showscale=False,
        hovertemplate=f"{rate_name} %{{y}}<br>Terminal growth %{{x}}<br>Implied price %{{text}} {currency}<extra></extra>",
        xgap=2, ygap=2))
    fig.update_layout(title=f"Implied share price ({currency}): {rate_name} vs terminal growth",
                      xaxis_title="Terminal growth rate", yaxis_title=rate_name,
                      yaxis_autorange="reversed", height=420, margin=dict(t=60, b=20))
    return fig


def render_heatmap(sens: dict, price: float | None, rate_name: str, base_rate: float,
                   base_g: float, currency: str):
    st.markdown("### Sensitivity: " + rate_name + " vs terminal growth")
    if sens["invalid"]:
        st.warning(f"{sens['invalid']} cell(s) have {rate_name} <= terminal growth (or an invalid "
                   "combination) and are blanked: the Gordon formula breaks down when the discount "
                   "rate does not exceed growth.")
    st.plotly_chart(heatmap_figure(sens, price, rate_name, base_rate, base_g, currency),
                    use_container_width=True)
    if price:
        st.caption("Green = implied price above the live market price; red = below. "
                   "Colour intensity = size of the gap.")
    else:
        st.caption("No live price available, so cells are not colour-coded.")


# ----------------------------------------------------------------------------
# 5. BANK MODE
# ----------------------------------------------------------------------------
BANK_BANNER = (
    "### Bank / financial: FCFF does not apply here\n"
    "**Why an unlevered FCF DCF breaks for a bank:**\n"
    "- Deposits and borrowings are the *raw material* of the business, not a financing choice, so "
    "'Enterprise Value + cash - debt' has no meaning: a bank's cash and debt are operating items.\n"
    "- Interest expense is the bank's cost of goods sold. Unlevering (EBIT, NOPAT) strips out the "
    "very thing that generates its profit.\n"
    "- CapEx, D&A and working capital are tiny next to the real reinvestment: growth in the loan book, "
    "which is funded by regulatory capital.\n"
    "- What can be paid to shareholders is capped by capital requirements, so value is built from "
    "**equity** cash flows (dividends) or from **book value + excess returns**.\n\n"
    "**What this app uses instead:** the Excess Return model, `Value = Book value + PV of (ROE - Ke) x Book value`, "
    "cross-checked against a Dividend Discount Model (they must agree under clean-surplus accounting)."
)


def render_bank(ticker: str, name: str, currency: str, base: dict | None, live: dict):
    st.warning(BANK_BANNER)
    price = live["price"]
    bank = (base or {}).get("bank", {})
    d_bv = bank.get("bvps") or live.get("bvps") or 0.0
    d_roe = bank.get("roe") or ((live.get("roe") or 0.10) * 100)
    d_pay = bank.get("payout") or ((live.get("payout") or 0.40) * 100)
    d_troe = bank.get("terminal_roe") or d_roe

    with st.sidebar:
        st.header("Assumptions (bank)")
        bvps = st.number_input(f"Book value per share ({currency})", min_value=0.0, value=float(d_bv),
                               step=0.1, key=f"bv_{ticker}")
        roe = st.number_input("Return on equity, explicit years (%)", 0.0, 60.0, float(round(d_roe, 1)),
                              0.1, key=f"roe_{ticker}") / 100
        payout = st.number_input("Payout ratio (%)", 0.0, 100.0, float(round(d_pay, 1)), 1.0,
                                 key=f"pay_{ticker}") / 100
        ke = st.slider("Cost of Equity (Ke)", 6.0, 14.0, 9.0, 0.25, format="%.2f%%", key="ke") / 100
        tg = st.slider("Terminal Growth Rate", 1.5, 3.5, 2.5, 0.1, format="%.1f%%", key="tg") / 100
        troe = st.number_input("Terminal ROE (%)", 0.0, 60.0, float(round(d_troe, 1)), 0.1,
                               key=f"troe_{ticker}", help="Long-run ROE after Year 5. Fading it toward Ke is more conservative.") / 100
        st.caption(f"Retention-funded growth in Years 1-5 = ROE x (1 - payout) = {fmt_pct(roe * (1 - payout))}.")

    if bvps <= 0 or roe <= 0:
        st.error("Enter a positive book value per share and ROE in the sidebar to run the model.")
        return
    try:
        res = excess_return_model(bvps, roe, payout, ke, tg, troe)
    except ValueError as e:
        st.error(str(e))
        return

    upside = (res["er_value"] / price - 1) if price else None
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Live share price ({currency})", f"{price:,.2f}" if price else "n/a")
    m2.metric(f"Excess-return value ({currency})", f"{res['er_value']:,.2f}")
    m3.metric("Upside / (downside)", f"{upside * 100:+.1f}%" if upside is not None else "n/a",
              delta=f"{upside * 100:+.1f}%" if upside is not None else None)
    m4.metric("Implied P/B (vs market P/B)",
              f"{res['implied_pb']:.2f}x" + (f"  ({price / bvps:.2f}x)" if price else ""))

    c1, c2, c3 = st.columns(3)
    c1.metric(f"DDM cross-check ({currency})", f"{res['ddm_value']:,.2f}")
    c2.metric("Terminal payout implied by g", fmt_pct(res["terminal_payout"]))
    c3.metric("Terminal value % of value", fmt_pct(res["tv_share_of_value"]))
    gap = abs(res["er_value"] - res["ddm_value"])
    if gap > 1e-6:
        st.error(f"Excess-return and DDM values differ by {gap:.6f}: the clean-surplus identity is broken.")
    else:
        st.caption("Clean-surplus check passed: the DDM value equals the excess-return value.")

    st.markdown(f"### 5-year excess return build ({currency} per share)")
    rows = res["rows"]
    table = pd.DataFrame({
        "Opening book value": [fmt_ps(r["open_bv"]) for r in rows],
        "Earnings = ROE x opening BV": [fmt_ps(r["earnings"]) for r in rows],
        "Dividends = payout x earnings": [fmt_ps(r["dividends"]) for r in rows],
        "Closing book value": [fmt_ps(r["close_bv"]) for r in rows],
        "Residual income = (ROE - Ke) x opening BV": [fmt_ps(r["residual"]) for r in rows],
        "Discount factor": [f"{r['df']:.4f}" for r in rows],
        "PV of residual income": [fmt_ps(r["pv_residual"]) for r in rows],
    }, index=[f"Year {r['year']}" for r in rows]).T
    st.dataframe(table, use_container_width=True)

    st.markdown("### Value bridge")
    st.dataframe(pd.DataFrame({f"{currency} / share": [
        fmt_ps(res["bv0"]), fmt_ps(res["sum_pv_residual"]), fmt_ps(res["tv_ri"]), fmt_ps(res["pv_tv_ri"]),
        fmt_ps(res["er_value"]), f"{price:,.2f}" if price else "n/a",
        f"{upside * 100:+.1f}%" if upside is not None else "n/a"]},
        index=["Book value today", "+ Sum of PV of residual income (Y1-5)", "Terminal residual-income value (at t=5)",
               "+ PV of terminal residual-income value", "= Excess-return value per share",
               "Live share price", "% upside / (downside)"]), use_container_width=True)

    def value_fn(k, g):
        return excess_return_model(bvps, roe, payout, k, g, troe)["er_value"]

    render_heatmap(sensitivity_grid(value_fn, ke, tg), price, "Cost of equity (Ke)", ke, tg, currency)

    def scenario_fn(p):
        text = (f"ROE {fmt_pct(p['roe'])}, payout {fmt_pct(p['payout'])}, Ke {fmt_pct(p['ke'])}, "
                f"terminal growth {fmt_pct(p['tg'])}, terminal ROE {fmt_pct(p['troe'])}")
        try:
            return excess_return_model(bvps, p["roe"], p["payout"], p["ke"], p["tg"], p["troe"])["er_value"], text
        except ValueError:
            return None, text

    render_thesis(ticker, price, currency, scenario_fn)

    with st.expander("Data notes"):
        for n in (base or {}).get("notes", []):
            st.write("- " + n)
        if base and base.get("bank_metrics"):
            st.table(pd.DataFrame({"Value": list(base["bank_metrics"].values())},
                                  index=list(base["bank_metrics"].keys())))
        if not base:
            st.write("- Book value, ROE and payout were pre-filled from Yahoo where available; verify them.")
    render_methodology()
    st.caption("Educational model - not investment advice. Single ROE for Years 1-5, then terminal ROE and growth.")


# ----------------------------------------------------------------------------
# 6. THESIS CARDS + METHODOLOGY
#    The commentary below is static, hand-written text (as of Nov 2026, based on the latest
#    annual results). Only the scenario VALUES are computed, by the same deterministic
#    functions as the main valuation, from the fixed preset assumptions in "presets".
# ----------------------------------------------------------------------------
THESIS: dict[str, dict] = {
    "AAPL": {
        "presets": {
            "bull": {"growth": 0.09, "margin": 0.35, "wacc": 0.085, "tg": 0.030},
            "base": {"growth": 0.06, "margin": 0.33, "wacc": 0.090, "tg": 0.025},
            "bear": {"growth": 0.03, "margin": 0.30, "wacc": 0.100, "tg": 0.020},
        },
        "cases": {
            "bull": {
                "headline": "Services and pricing power lift both growth and margin.",
                "drivers": [
                    "Services (about $109bn, 26% of revenue in FY2025) keeps compounding at a higher margin than hardware, pushing operating margin above FY2026's 33.0%.",
                    "Upgrade cycles and new categories sustain high-single-digit growth on a $478.8bn FY2026 revenue base.",
                    "Capital-light model (FY2026 CapEx $9.0bn vs D&A $13.4bn) funds heavy buybacks (about $91bn repurchased in FY2025), shrinking the share count.",
                ],
                "risks": [
                    "This case uses a favourable 8.5% WACC and 3.0% terminal growth; small changes swing the answer a lot (see the heatmap).",
                ],
            },
            "base": {
                "headline": "Growth normalizes to mid-single digits at today's margin.",
                "drivers": [
                    "FY2026 revenue grew about 15% ($416.2bn to $478.8bn); a base case assumes that pace does not repeat.",
                    "Operating margin holds near 33% as Services mix offsets hardware cost pressure.",
                ],
                "risks": [
                    "Apple said Q4 gross margin included about 1 point from tariff refunds, so the margin starting point may be slightly flattered.",
                ],
            },
            "bear": {
                "headline": "Growth stalls and margins compress.",
                "drivers": [
                    "Regulatory pressure on App Store fees and search-default payments could cut high-margin Services revenue (a risk, not a certainty).",
                    "Tariffs and weaker China demand slow hardware; growth falls to about 3%.",
                ],
                "risks": [
                    "The balance sheet cushions the downside ($136.9bn cash and securities vs $80.1bn debt); the bigger risk is multiple compression, which a DCF does not capture directly.",
                ],
            },
        },
    },
    "NVDA": {
        "presets": {
            "bull": {"growth": 0.20, "margin": 0.55, "wacc": 0.090, "tg": 0.030},
            "base": {"growth": 0.12, "margin": 0.52, "wacc": 0.100, "tg": 0.025},
            "bear": {"growth": 0.05, "margin": 0.40, "wacc": 0.110, "tg": 0.020},
        },
        "cases": {
            "bull": {
                "headline": "The AI infrastructure build-out keeps compounding with margins near 55%.",
                "drivers": [
                    "FY2026 revenue rose 65% to $215.9bn, and Q1 FY2027 revenue of $81.6bn was up 85% year on year.",
                    "Data Center is about 90% of revenue and new platforms (Blackwell Ultra, then the next generation) support pricing.",
                    "FY2026 operating margin was 60.4%; the slider caps target margin at 55%.",
                ],
                "risks": [
                    "20% growth for five years on a $216bn base is very demanding; the result is highly sensitive to it.",
                ],
            },
            "base": {
                "headline": "Growth fades sharply from today's pace and margins normalize toward the low 50s.",
                "drivers": [
                    "The law of large numbers: growth must decelerate as the revenue base gets this big.",
                    "GAAP gross margin already fell from 75.0% to 71.1% in FY2026, so some normalization is plausible.",
                ],
                "risks": [
                    "Hyperscaler spending is lumpy; a pause in orders would show up quickly in revenue.",
                ],
            },
            "bear": {
                "headline": "AI spending digests while rivals and custom chips erode share and margin.",
                "drivers": [
                    "Customers' in-house chips and rival accelerators pressure pricing.",
                    "China was 9.1% of FY2026 revenue (19.2% in FY2025) and the outlook assumes no China Data Center compute revenue.",
                ],
                "risks": [
                    "Operating leverage works in reverse: operating expenses rose 41% in FY2026, so a revenue stall hits margin hard.",
                ],
            },
        },
    },
    "MSFT": {
        "presets": {
            "bull": {"growth": 0.16, "margin": 0.47, "wacc": 0.085, "tg": 0.030},
            "base": {"growth": 0.13, "margin": 0.45, "wacc": 0.090, "tg": 0.025},
            "bear": {"growth": 0.08, "margin": 0.40, "wacc": 0.100, "tg": 0.020},
        },
        "cases": {
            "bull": {
                "headline": "Azure and Copilot monetize the AI CapEx and margin holds in the mid-40s.",
                "drivers": [
                    "Azure grew 41% to over $100bn in FY2026; Microsoft Cloud revenue was $214.4bn (+27%).",
                    "Microsoft 365 Copilot passed 30 million paid seats, layering high-margin revenue on a huge installed base.",
                    "Management guided to another year of double-digit revenue and operating-income growth in FY2027.",
                ],
                "risks": [
                    "FY2026 cash CapEx was about $116bn (+80%) and FY2027 is guided to roughly $175bn; the returns must justify it.",
                ],
            },
            "base": {
                "headline": "Double-digit growth with margin slipping slightly as depreciation rises.",
                "drivers": [
                    "Revenue growth moderates from 18% in FY2026 to the low teens.",
                    "Management expects FY2027 operating margin to decline by less than one point as depreciation climbs.",
                ],
                "risks": [
                    "The model's CapEx fade (about 3.0x to 1.10x D&A by Year 5) is the single biggest swing factor; if heavy CapEx persists, value is lower.",
                ],
            },
            "bear": {
                "headline": "AI demand disappoints while the cost base is already locked in.",
                "drivers": [
                    "Heavy CapEx turns into depreciation, pressing operating margin toward 40%.",
                    "Growth slows toward high single digits if enterprise AI adoption lags.",
                ],
                "risks": [
                    "Free cash flow was only about $67bn in FY2026 (third-party figure) despite $155bn of operating income, because of CapEx.",
                ],
            },
        },
    },
    "D05.SI": {
        "presets": {
            "bull": {"roe": 0.162, "payout": 0.79, "ke": 0.085, "tg": 0.030, "troe": 0.140},
            "base": {"roe": 0.155, "payout": 0.79, "ke": 0.090, "tg": 0.025, "troe": 0.120},
            "bear": {"roe": 0.130, "payout": 0.79, "ke": 0.100, "tg": 0.020, "troe": 0.100},
        },
        "cases": {
            "bull": {
                "headline": "Fee and wealth growth offset rate headwinds and ROE stays high.",
                "drivers": [
                    "Fee income grew 15% to a record S$5.86bn in 2025, led by wealth management (+29%).",
                    "Deposits grew a record S$64bn, mostly low-cost CASA, which supports net interest income.",
                    "The S$0.60 capital return dividend is intended to be maintained through FY2027, barring unforeseen circumstances.",
                ],
                "risks": [
                    "This case assumes a lower 8.5% cost of equity and a 14% terminal ROE, both generous.",
                ],
            },
            "base": {
                "headline": "Flat income, slightly lower profit in 2026, ROE drifts down toward 12%.",
                "drivers": [
                    "Management guides 2026 total income around 2025 levels and net profit slightly below.",
                    "Net interest margin fell 12bp to 2.01% in 2025 as SORA dropped from 3.4-3.8% (Jan 2024) to 0.9-1.5% (Jan 2026); hedging cushioned the hit.",
                ],
                "risks": [
                    "The 15% global minimum tax already cut 2025 net profit by 3% despite record pre-tax profit.",
                ],
            },
            "bear": {
                "headline": "Lower rates and higher credit costs squeeze returns toward the cost of equity.",
                "drivers": [
                    "Further rate cuts compress margin again and fee growth cannot fully replace it.",
                    "The NPL ratio is a stable 1.0% today, but specific allowances rose to 19bp of loans; a property or trade shock would push them higher.",
                ],
                "risks": [
                    "If ROE converges to the cost of equity, value converges to book value (S$24.29 per share): the premium to book is what is at stake.",
                ],
            },
        },
    },
    "GRAB": {
        "presets": {
            "bull": {"growth": 0.20, "margin": 0.18, "wacc": 0.100, "tg": 0.030},
            "base": {"growth": 0.18, "margin": 0.12, "wacc": 0.110, "tg": 0.025},
            "bear": {"growth": 0.10, "margin": 0.06, "wacc": 0.130, "tg": 0.020},
        },
        "cases": {
            "bull": {
                "headline": "Scale delivers the 2028 targets and margins expand sharply.",
                "drivers": [
                    "2026 guidance: revenue of $4.04-4.10bn (+20-22%) and adjusted EBITDA of $700-720m; 2028 target of $1.5bn adjusted EBITDA.",
                    "2025 was the first full year of net profit ($200m) and a $500m buyback was authorized.",
                ],
                "risks": [
                    "The model starts from a 1.9% operating margin; this case needs about 18% by Year 5, a climb of roughly 16 points.",
                ],
            },
            "base": {
                "headline": "About 18% growth with operating margin expanding to roughly 12%.",
                "drivers": [
                    "Revenue grew 20% in 2025 to $3.37bn; Mobility is the most profitable segment (8.7% adjusted EBITDA margin) and Deliveries margin is expanding (2.2% in Q4).",
                    "Advertising and operating leverage on regional corporate costs help margins.",
                ],
                "risks": [
                    "Incentives were 10.4% of On-Demand GMV in Q4; heavy promotions limit how fast margin can expand.",
                ],
            },
            "bear": {
                "headline": "Competition and credit losses stall profitability.",
                "drivers": [
                    "Financial Services is loss-making (adjusted EBITDA loss of $110m in 2025) and the loan book grew 120% to $1.18bn, raising credit-loss risk.",
                    "Growth slows toward 10% if competitors escalate incentives.",
                ],
                "risks": [
                    "Gross cash of $7.4bn includes cash backing customer deposits, and $1.5bn of convertibles add both debt and dilution, so the equity bridge may overstate value.",
                ],
            },
        },
    },
}


def render_thesis(ticker: str, price: float | None, currency: str, scenario_fn):
    """Bull / Base / Bear tabs. scenario_fn(preset) -> (value or None, assumptions text)."""
    st.markdown("### Bull / Base / Bear thesis")
    th = THESIS.get(ticker)
    if not th:
        st.caption("Thesis cards are written for the five featured tickers (AAPL, NVDA, MSFT, D05.SI, GRAB).")
        return
    tabs = st.tabs(["Bull Case", "Base Case", "Bear Case"])
    for tab, key in zip(tabs, ("bull", "base", "bear")):
        with tab:
            case, preset = th["cases"][key], th["presets"][key]
            value, assumptions = scenario_fn(preset)
            st.markdown(f"**{case['headline']}**")
            c1, c2 = st.columns(2)
            c1.metric(f"Scenario value ({currency} / share)", f"{value:,.2f}" if value is not None else "n/a")
            c2.metric("vs live price", f"{(value / price - 1) * 100:+.1f}%" if (value is not None and price) else "n/a")
            st.caption("Preset assumptions: " + assumptions)
            d_col, r_col = st.columns(2)
            with d_col:
                st.markdown("**Key drivers**")
                for d in case["drivers"]:
                    st.markdown("- " + d)
            with r_col:
                st.markdown("**Valuation risks**")
                for r in case["risks"]:
                    st.markdown("- " + r)
    st.caption("Illustrative scenarios written for this project (Nov 2026) from each company's latest annual results. "
               "The preset assumptions are fixed and do not move with the sidebar (they do use your tax, NWC and "
               "CapEx settings). Not forecasts or investment advice. Edit THESIS in app.py to change them.")


METHODOLOGY = """
**(a) What problem this solves**
- **Static Excel models go stale.** Someone has to re-key prices and financials, and the assumptions are buried in cells.
  Here the live price and latest annual statements are pulled and validated automatically, every number recalculates the
  moment you move a slider, and if Yahoo fails the app falls back to a clearly labelled filing baseline instead of breaking.
- **Sector-blind screeners apply one formula to everything.** A bank has no meaningful EBIT, CapEx or net debt, so a generic
  DCF gives nonsense. This tool detects banks and insurers and switches to an equity-based model, and it flags other traps
  (heavy AI CapEx, convertible notes, cash that backs customer deposits).

**(b) Modelling rules**
- **Mid-year discounting:** cash flows are discounted at t = 0.5, 1.5, 2.5, 3.5, 4.5. The Gordon-growth terminal value is
  discounted at t = 4.5 to match; an exit-multiple terminal value would be discounted at t = 5.0. The valuation date is the
  latest fiscal year-end (no stub-period adjustment).
- **Terminal CapEx normalization:** CapEx / D&A holds at the base-year ratio in Years 1-2, fades linearly to 1.10x by Year 5
  and stays at 1.10x in the terminal year, so steady-state CapEx is consistent with 2.5% perpetual growth. Sanity cards show the
  implied exit EV/EBITDA and terminal value as a % of EV.
- **Banks use Excess Return:** value = book value + PV of (ROE - Ke) x book value, cross-checked against a Dividend Discount
  Model. Under clean-surplus accounting the two must be equal, so the app flags any gap.
- **Data hygiene:** CapEx sign is normalized with abs(), operating income is used before Yahoo's EBIT row, live data must pass
  sanity checks, and fiscal periods are never mixed (it is all-live or all-cached).

**(c) Deterministic maths vs commentary**
- Every number comes from plain Python functions (`project_ufcf`, `dcf_equity_value`, `excess_return_model`). The same inputs
  always give the same outputs and no language model runs at run time.
- The Bull / Base / Bear text is static and hand-written. Its only numbers are scenario values computed by those same functions
  from fixed presets, so commentary cannot change the maths and the maths cannot be talked into an answer.
- **Known limits:** constant D&A % of revenue, simple tax and working-capital assumptions, no stub period, and Yahoo's
  definitions of cash and debt differ from the filings.
"""


def render_methodology():
    with st.expander("Problem Solved & Methodology"):
        st.markdown(METHODOLOGY)


# ----------------------------------------------------------------------------
# 7. APP
# ----------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Live Dynamic DCF", page_icon="📈", layout="wide")
    st.title("📈 Live Dynamic DCF")

    if "ticker" not in st.session_state:
        st.session_state.ticker = "AAPL"

    # ---- ticker selection -------------------------------------------------
    cols = st.columns(len(QUICK_TICKERS) + 1)
    for c, t in zip(cols, QUICK_TICKERS):
        c.button(t, key=f"btn_{t}", on_click=_set_ticker, args=(t,), use_container_width=True,
                 type="primary" if st.session_state.ticker == t else "secondary")
    cols[-1].text_input("Custom ticker", key="custom_input", on_change=_custom_changed,
                        placeholder="Custom ticker, e.g. TSLA", label_visibility="collapsed")
    ticker = st.session_state.ticker

    with st.spinner(f"Loading {ticker}..."):
        data, status, live, base, problems = resolve_data(ticker)

    name = (base or {}).get("name") or live.get("name") or ticker
    currency = (base or {}).get("currency") or live.get("currency") or "USD"
    st.subheader(f"{name} ({ticker})")

    is_financial = bool(base and base.get("is_financial")) or any(
        k in (live.get("industry") or "").lower() for k in ("bank", "insurance"))

    # ---- status badge -----------------------------------------------------
    if is_financial:
        if base:
            status_badge("cached", "CACHED FILING BASELINE",
                         f"{base['source']} ({base['period']}); price from yfinance if available.")
        elif live["price"]:
            status_badge("live", "LIVE MARKET DATA", "Price and ratios from yfinance: verify book value, ROE and payout.")
        else:
            status_badge("bad", "DATA INCOMPLETE", "No price or ratios returned by yfinance.")
    elif status == "live":
        status_badge("live", "LIVE MARKET DATA",
                     f"Price and statements from yfinance; latest annual period ending {live['period_end']}.")
    elif status == "cached":
        why = ("incomplete" if any("missing" in p for p in problems) else "failed sanity checks")
        status_badge("cached", "CACHED FILING BASELINE",
                     f"Yahoo statements were {why}, so all financials come from {base['source']} ({base['period']}).")
    else:
        status_badge("bad", "DATA INCOMPLETE", "Yahoo did not return a usable set of fields.")

    if is_financial:
        render_bank(ticker, name, currency, base, live)
        return

    if status == "incomplete":
        st.error("Problems with Yahoo's data for this ticker: " + "; ".join(problems) +
                 ". No cached baseline exists for it, so no valuation can be run.")
        return
    if status == "cached" and problems:
        st.caption("Live data rejected: " + "; ".join(problems))

    # ---- price ------------------------------------------------------------
    price = live["price"]
    if price is None:
        price = st.sidebar.number_input(f"Share price ({currency}) - live feed unavailable, enter manually",
                                        min_value=0.0, value=0.0, step=0.5)
        price = price or None

    # ---- sidebar sliders --------------------------------------------------
    cur_margin = data["ebit"] / data["revenue"]
    margin_default = min(55.0, max(5.0, round(cur_margin * 100 * 2) / 2))
    with st.sidebar:
        st.header("Assumptions")
        growth = st.slider("5-Year Revenue Growth (annual)", 2.0, 20.0, 8.0, 0.5,
                           format="%.1f%%", key=f"g_{ticker}") / 100
        margin = st.slider("Target EBIT Margin (reached in Year 5)", 5.0, 55.0, margin_default, 0.5,
                           format="%.1f%%", key=f"m_{ticker}") / 100
        wacc = st.slider("WACC", 6.0, 14.0, 9.0, 0.25, format="%.2f%%", key="wacc") / 100
        tg = st.slider("Terminal Growth Rate", 1.5, 3.5, 2.5, 0.1, format="%.1f%%", key="tg") / 100
        with st.expander("Other assumptions"):
            tax = st.number_input("Cash tax rate on EBIT (%)", 0.0, 40.0, 21.0, 0.5) / 100
            nwc = st.number_input("Change in NWC (% of change in revenue)", -10.0, 30.0, 5.0, 0.5) / 100
            kt = st.number_input("Terminal CapEx / D&A (x)", 0.8, 2.0, TERMINAL_CAPEX_MULT_DEFAULT, 0.05,
                                 help="CapEx fades from the base-year ratio to this multiple over Years 3-5 and stays "
                                      "there in the terminal year. 1.10x = maintenance CapEx plus a little for growth.")
        st.caption(f"Base-year EBIT margin: {fmt_pct(cur_margin)}. Margin moves linearly to the target.")

    # ---- valuation --------------------------------------------------------
    rows, term, res = run_dcf(data, growth, margin, tax, nwc, kt, wacc, tg)
    intrinsic = res["per_share"]
    upside = (intrinsic / price - 1) if price else None

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Live share price ({currency})", f"{price:,.2f}" if price else "n/a")
    m2.metric(f"Implied intrinsic price ({currency})", f"{intrinsic:,.2f}")
    m3.metric("Upside / (downside)", f"{upside * 100:+.1f}%" if upside is not None else "n/a",
              delta=f"{upside * 100:+.1f}%" if upside is not None else None)
    m4.metric(f"Enterprise value ({currency} m)", fmt_m(res["enterprise_value"]))

    if term["ufcf"] <= 0:
        st.error("Terminal-year UFCF is zero or negative, so the Gordon terminal value is not meaningful.")
    if res["equity_value"] <= 0:
        st.error("Implied equity value is zero or negative.")

    # ---- UFCF bridge ------------------------------------------------------
    st.markdown(f"### 5-year unlevered free cash flow bridge ({currency} millions)")
    st.dataframe(ufcf_table(rows, term, res, wacc), use_container_width=True)
    st.info("**Discounting:** mid-year convention (cash flows at t = 0.5, 1.5, ... 4.5), valuation date = latest fiscal "
            "year-end (no stub-period adjustment). The Gordon-growth terminal value is discounted at t = 4.5 to match "
            "the mid-year stream; an **exit-multiple** terminal value would instead be discounted at t = 5.0. "
            "**Terminal year:** CapEx is normalized to the terminal CapEx / D&A multiple.")

    # ---- terminal value cards --------------------------------------------
    st.markdown("### Terminal value sanity checks")
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Terminal value ({currency} m, at t = {res['tv_period']:.1f})", fmt_m(res["terminal_value"]))
    c2.metric("Implied exit EV / EBITDA", f"{res['implied_exit_multiple']:.1f}x",
              help="Terminal value rolled forward half a year to t = 5, divided by Year-5 EBITDA (EBIT + D&A).")
    c3.metric("Terminal value as % of EV", fmt_pct(res["tv_share_of_ev"]))
    if res["tv_share_of_ev"] > 0.80:
        st.warning("Terminal value is more than 80% of EV: the valuation leans heavily on perpetuity assumptions.")
    if res["implied_exit_multiple"] > 25:
        st.warning("Implied exit EV/EBITDA above 25x: compare with where mature peers trade before trusting this TV.")

    # ---- EV -> equity bridge ---------------------------------------------
    st.markdown("### Enterprise value to equity value")
    left, right = st.columns([1, 1.3])
    with left:
        bridge = pd.DataFrame({
            f"{currency} m": [
                fmt_m(res["sum_pv_ufcf"]), fmt_m(res["terminal_value"]), fmt_m(res["pv_terminal"]),
                fmt_m(res["enterprise_value"]), fmt_m(res["cash"]), fmt_m(-res["debt"]),
                fmt_m(res["equity_value"]), f"{data['shares']:,.0f}", f"{intrinsic:,.2f}",
                f"{price:,.2f}" if price else "n/a",
                f"{upside * 100:+.1f}%" if upside is not None else "n/a",
            ]},
            index=["Sum of PV of UFCF (Y1-5)", f"Terminal value (undiscounted, at t={res['tv_period']:.1f})",
                   "PV of terminal value", "Enterprise value", "+ Cash & investments", "- Total debt",
                   "Equity value", "Diluted shares (m)", "Implied intrinsic price per share",
                   "Live share price", "% upside / (downside)"])
        st.dataframe(bridge, use_container_width=True)
    with right:
        st.plotly_chart(bridge_chart(res, currency), use_container_width=True)

    # ---- sensitivity heatmap ----------------------------------------------
    def value_fn(w, g):
        return run_dcf(data, growth, margin, tax, nwc, kt, w, g)[2]["per_share"]

    render_heatmap(sensitivity_grid(value_fn, wacc, tg), price, "WACC", wacc, tg, currency)

    def scenario_fn(p):
        text = (f"revenue growth {fmt_pct(p['growth'])}, target EBIT margin {fmt_pct(p['margin'])}, "
                f"WACC {fmt_pct(p['wacc'])}, terminal growth {fmt_pct(p['tg'])}")
        try:
            return run_dcf(data, p["growth"], p["margin"], tax, nwc, kt, p["wacc"], p["tg"])[2]["per_share"], text
        except ValueError:
            return None, text

    render_thesis(ticker, price, currency, scenario_fn)

    # ---- data transparency -------------------------------------------------
    with st.expander("Base-year inputs and data notes"):
        src = "yfinance (live)" if status == "live" else f"{base['source']} - {base['period']}"
        st.write(f"**Source:** {src}")
        st.table(pd.DataFrame({"Value": [fmt_m(data[f]) for f in FIELDS]},
                              index=[FIELD_LABELS[f] for f in FIELDS]))
        if status == "live":
            st.write("- Yahoo 'Total Debt' includes lease liabilities, and its cash line may exclude "
                     "long-term securities, so live and cached figures are not defined identically.")
            st.write("- Yahoo's CapEx is reported negative and is converted with abs(); EBIT uses 'Operating Income' first.")
        for n in (base or {}).get("notes", []) if status == "cached" else []:
            st.write("- " + n)
    render_methodology()
    st.caption("Educational model - not investment advice. Mid-year discounting, Gordon-growth terminal value on a "
               "normalized terminal year, D&A held at base-year % of revenue.")


if __name__ == "__main__":
    main()
