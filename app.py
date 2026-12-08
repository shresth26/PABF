"""
Solar Fleet Forecasting - Streamlit term project app
PGPEIA501 Predictive Analytics for Business Forecasting

Run:  pip install -r requirements.txt
      python -m streamlit run app.py
Keep the folder  .streamlit/config.toml  next to this file (forces the light theme).
Data: NREL Alabama solar 2006 (137 plants, 10-min). Put solar_AL.txt next to this file,
      or the app downloads it automatically, or upload it from the sidebar.
"""
import os, io, gzip, urllib.request
import numpy as np, pandas as pd
import plotly.express as px, plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Solar Fleet Forecasting", page_icon="☀️", layout="wide")
SEED = 42
URL = ("https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/"
       "master/solar-energy/solar_AL.txt.gz")
BASE = "Persistence (copy latest)"
MODELS = [BASE, "Seasonal average (past days)", "Ridge regression", "Gradient boosting", "Neural network"]
MONTHS = {"Sep": 9, "Oct": 10, "Nov": 11, "Dec": 12}
ORANGE, BLUE = "#d9730d", "#2b6cb0"

st.markdown("""<style>
button[data-baseweb="tab"]{padding:14px 26px;margin-right:6px;background:#f6f3ec;border-radius:10px 10px 0 0}
button[data-baseweb="tab"] p, button[data-baseweb="tab"] div[data-testid="stMarkdownContainer"] p{font-size:1.35rem!important;font-weight:700!important}
button[data-baseweb="tab"][aria-selected="true"]{background:#fde8d2;border-bottom:4px solid #d9730d}
div[data-baseweb="tab-highlight"]{height:4px;background:#d9730d}
.hero{background:linear-gradient(120deg,#fff3e0,#fde8d2);border-radius:16px;padding:26px 30px;margin-bottom:14px}
.hero h1{margin:0 0 6px;font-size:2.1rem}.hero p{font-size:1.1rem;margin:4px 0}
.card{border:1px solid #e4e2da;border-radius:14px;padding:16px 18px;background:#fff;height:100%}
.card h4{margin:0 0 6px}.step{font-size:2rem;font-weight:800;color:#d9730d}
.big{font-size:1.1rem}
</style>""", unsafe_allow_html=True)


def show(fig, h=340):
    """Always draw charts with a white template so lines stay visible."""
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=50, b=10),
                      font=dict(size=14, color="#1c1c1a"), paper_bgcolor="white", plot_bgcolor="white",
                      legend_title_text="")
    st.plotly_chart(fig, theme=None)


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading the solar dataset (first run downloads it)...")
def load_raw(upload_bytes=None):
    if upload_bytes is not None:
        raw = pd.read_csv(io.BytesIO(upload_bytes), header=None)
    elif os.path.exists("solar_AL.txt"):
        raw = pd.read_csv("solar_AL.txt", header=None)
    else:
        with urllib.request.urlopen(URL, timeout=90) as r:
            raw = pd.read_csv(io.BytesIO(gzip.decompress(r.read())), header=None)
        raw.to_csv("solar_AL.txt", header=False, index=False)
    raw.index = pd.date_range("2006-01-01", periods=len(raw), freq="10min")
    return raw


@st.cache_data
def fleet_hourly(_raw, key):
    return _raw.sum(axis=1).resample("1h").mean()


def build_features(y, H):
    """Every clue is something we would genuinely know H hours before the target hour."""
    df = pd.DataFrame({"y": y})
    for k in range(3):
        df[f"latest_{k}"] = y.shift(H + k)
    for L in (24, 48, 168):
        df[f"same_hour_{L}h_ago"] = y.shift(L * -(-H // L))
    df["avg_last_24h"] = y.rolling(24).mean().shift(H)
    base = 24 * -(-H // 24)
    df["best_recent_for_hour"] = y.groupby(y.index.hour).transform(lambda s: s.shift(base).rolling(14, min_periods=3).max())
    h, d = y.index.hour, y.index.dayofyear
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    df["season_sin"], df["season_cos"] = np.sin(2 * np.pi * d / 365), np.cos(2 * np.pi * d / 365)
    df["_persist"] = y.shift(H)
    df["_snaive"] = pd.concat([y.shift(base + k) for k in (0, 24, 48, 144)], axis=1).mean(axis=1)
    return df.dropna()


def fit_predict(name, tr, te, feats):
    if name == BASE: return te["_persist"].values
    if name == "Seasonal average (past days)": return te["_snaive"].values
    if name == "Ridge regression":
        sc = StandardScaler().fit(tr[feats])
        return np.clip(Ridge(alpha=1.0).fit(sc.transform(tr[feats]), tr.y).predict(sc.transform(te[feats])), 0, 1)
    if name == "Gradient boosting":
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=24,
                                          min_samples_leaf=20, random_state=SEED).fit(tr[feats], tr.y)
        return np.clip(m.predict(te[feats]), 0, 1)
    sc = StandardScaler().fit(tr[feats]); P = []
    for s in range(3):
        m = MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-3, max_iter=400, early_stopping=True,
                         random_state=SEED + s).fit(sc.transform(tr[feats]), tr.y)
        P.append(m.predict(sc.transform(te[feats])))
    return np.clip(np.mean(P, axis=0), 0, 1)


@st.cache_data(show_spinner="Training the forecasters (this takes about 20 seconds)...")
def backtest(_fleet, key, H, months, models):
    cap = float(_fleet.max())
    D = build_features(_fleet / cap, H)
    feats = [c for c in D.columns if c != "y" and not c.startswith("_")]
    out, idx, act = {m: [] for m in models}, [], []
    for mo in months:
        a = pd.Timestamp(2006, mo, 1)
        te = D[a: a + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23)]
        tr = D[: a - pd.Timedelta(hours=1)]
        for m in models:
            out[m].append(fit_predict(m, tr, te, feats))
        idx.append(te.index); act.append(te.y.values)
    idx = idx[0].append(idx[1:]) if len(idx) > 1 else idx[0]
    res = pd.DataFrame({"actual": np.concatenate(act) * cap,
                        **{m: np.concatenate(v) * cap for m, v in out.items()}}, index=idx)
    return res, cap, feats


# ------------------------------------------------------------------ sidebar (plain English)
st.sidebar.title("☀️ Control panel")
with st.sidebar.expander("Use my own data file"):
    up = st.file_uploader("solar_AL.txt", type=["txt", "csv"])
try:
    raw = load_raw(up.getvalue() if up else None)
except Exception as e:
    st.error(f"Could not load data automatically ({e}). Upload solar_AL.txt in the sidebar.")
    st.stop()
fleet = fleet_hourly(raw, len(raw))
CAP = float(fleet.max())

st.sidebar.markdown("### ① What should we forecast?")
mode = st.sidebar.radio("Forecast type", ["Tomorrow, hour by hour (day-ahead)", "Just the next hour (intra-day)", "Choose my own"],
                        label_visibility="collapsed",
                        help="Day-ahead is what the operator must promise the grid each morning. Next-hour is a quick correction.")
H = 24 if mode.startswith("Tomorrow") else 1 if mode.startswith("Just") else st.sidebar.slider("Hours ahead", 1, 24, 6)

st.sidebar.markdown("### ② Which months should we test on?")
months_sel = st.sidebar.multiselect("Months", list(MONTHS), default=list(MONTHS), label_visibility="collapsed")
st.sidebar.caption("Think of it as a practice exam. For each month you pick, the forecasters study only the months "
                   "BEFORE it, then predict it. No peeking at the answers.")

st.sidebar.markdown("### ③ Which forecasters compete?")
models_sel = st.sidebar.multiselect("Forecasters", MODELS, default=MODELS, label_visibility="collapsed")
st.sidebar.caption("Keep 'Persistence' selected: it is the simple benchmark every other forecaster must beat.")
HTXT = "tomorrow, hour by hour" if H == 24 else f"{H} hour{'s' if H > 1 else ''} ahead"

tabs = st.tabs(["① The Problem", "② The Data", "③ The Forecasts", "④ The Money", "⑤ How It Works"])

# ------------------------------------------------------------------ 1 problem
with tabs[0]:
    ratio = np.median([1 - g.min() / g.max() for _, g in fleet.resample("D").sum().groupby(lambda d: d.month)])
    rev = fleet.sum() * 50 / 1e6
    st.markdown(f"""<div class="hero"><h1>Can we guess tomorrow's solar power, and what is a wrong guess worth?</h1>
<p>Every morning, a solar operator must <b>promise the grid</b> how much electricity it will deliver, hour by hour, tomorrow.
The sun doesn't read the schedule. A cloudy afternoon turns a promise into a penalty.</p></div>""", unsafe_allow_html=True)
    st.info("👈 Use the control panel on the left to choose what to forecast, then walk through the tabs from ① to ⑤.")

    c = st.columns(4)
    c[0].metric("Solar farms in the fleet", raw.shape[1])
    c[1].metric("Peak output (hourly)", f"{CAP:,.0f} MW")
    c[2].metric("Electricity per year", f"{fleet.sum()/1e6:.1f} TWh")
    c[3].metric("Worth (at an assumed $50/MWh)", f"${rev:,.0f}M / yr")

    st.markdown("### The situation")
    st.markdown(f"""<div class="big">Imagine you manage <b>{raw.shape[1]} solar farms across Alabama</b>. Today you must tell the grid operator exactly how
many megawatt-hours you will deliver in each hour tomorrow. Then tomorrow happens:<br><br>
🌥️ <b>Clouds roll in and you deliver less than promised</b> → you buy replacement power at a penalty price.<br>
☀️ <b>It's sunnier than expected and you deliver more</b> → the extra power is sold cheaply or wasted.<br><br>
How big is the swing? In a typical month, the gloomiest day produces only
<b>{(1 - ratio) * 100:.0f}%</b> of what the sunniest day does. Guessing well is hard, and guessing badly is expensive.</div>""",
                unsafe_allow_html=True)

    st.markdown("### Why it matters")
    a, b, d = st.columns(3)
    a.markdown('<div class="card"><h4>💰 Money</h4>Imbalance penalties hit every hour of every day. Across a fleet this size, even small accuracy gains add up. Tab ④ puts a dollar figure on it.</div>', unsafe_allow_html=True)
    b.markdown('<div class="card"><h4>🔌 Reliability</h4>When solar under-delivers, the grid scrambles for backup. A good forecast tells operators how much backup to keep on standby, and when.</div>', unsafe_allow_html=True)
    d.markdown('<div class="card"><h4>🌍 Climate</h4>Backup power is usually gas or coal. The better solar is predicted, the less fossil power is kept running "just in case".</div>', unsafe_allow_html=True)

    st.markdown("### What we are asking, and how we will know we succeeded")
    st.success("**Question:** Using only past output and the calendar, how accurately can we forecast the fleet's hourly power, and how much is that accuracy worth?\n\n"
               "**Success looks like:** our forecasters beat the simplest possible guess (*'it'll be the same as the latest value we know'*), and the improvement shows up as lower penalty cost and a smaller backup reserve.")

    st.markdown("### How this dashboard answers it")
    s = st.columns(4)
    for col, n, t, tx in zip(s, "1234", ["② The Data", "③ The Forecasts", "④ The Money", "⑤ How It Works"],
                             ["Look at a year of real output from 137 farms.", "Five forecasters compete in an honest practice exam.",
                              "Turn forecast mistakes into dollars and backup power.", "Plain-English method, plus the limits of this work."]):
        col.markdown(f'<div class="card"><div class="step">{n}</div><b>{t}</b><br>{tx}</div>', unsafe_allow_html=True)

    with st.expander("📖 Jargon decoder (short and plain)"):
        st.markdown("""
- **MW / MWh**: megawatts (power right now) and megawatt-hours (energy over an hour). Here, one MW for one hour = 1 MWh.
- **Day-ahead / intra-day**: forecasting tomorrow, hour by hour, versus forecasting just the next hour or few hours.
- **Persistence**: the simplest guess, "the future will look like the latest value we know". Every fancy model must beat it.
- **RMSE / average miss**: how far off the forecast is, in MW. RMSE punishes big misses more.
- **Error % of capacity**: the typical miss as a percentage of the fleet's peak output. Easier to compare across projects.
- **Shortfall / surplus**: delivering *less* than promised / delivering *more* than promised.
- **Reserve**: backup power kept on standby to cover a bad hour.
- **Walk-forward test**: a practice exam where the models only study earlier months before predicting the next one.
""")

# ------------------------------------------------------------------ 2 data
with tabs[1]:
    st.header("What does a year of solar output look like?")
    st.write("Real data: the output of 137 Alabama solar farms, recorded every 10 minutes through 2006 (52,560 readings, none missing). "
             "We add the farms together and look at the fleet as one big power station.")
    daily = fleet.resample("D").sum().rename("MWh")
    fig = px.line(daily, title="Energy produced each day (MWh)"); fig.update_traces(line_color=ORANGE); fig.update_layout(showlegend=False)
    show(fig)
    st.caption("📌 Summer days produce more than winter days, but look at how jagged the line is. Those sudden dips are cloudy days, and they are what makes forecasting hard.")
    c1, c2 = st.columns(2)
    mo = c1.selectbox("Pick a month to see a typical day", list(range(1, 13)), index=5, format_func=lambda m: pd.Timestamp(2006, m, 1).strftime("%B"))
    sub = fleet[fleet.index.month == mo]; prof = sub.groupby(sub.index.hour).mean()
    fig = px.bar(x=prof.index, y=prof.values, labels={"x": "Hour of day", "y": "Average MW"}, title="A typical day")
    fig.update_traces(marker_color=ORANGE); show(fig, 300)
    c1.caption("☀️ Output rises with the sun, peaks around midday, and is zero at night. This predictable shape is the 'easy part' of forecasting.")
    pc = raw.max().sort_values(ascending=False)
    fig = px.histogram(pc, nbins=25, labels={"value": "Peak MW of a single farm"}, title="Size of the 137 farms"); fig.update_traces(marker_color=BLUE)
    fig.update_layout(showlegend=False); show(fig, 300)
    c2.caption("🏭 Mostly small farms with a few large ones. Our forecasts are for the combined fleet, where small mistakes at individual farms partly cancel out.")
    k1, k2, k3 = st.columns(3)
    k1.metric("Gloomiest day", f"{daily.min():,.0f} MWh"); k2.metric("Sunniest day", f"{daily.max():,.0f} MWh")
    k3.metric("Day-to-day swing", f"±{daily.std() / daily.mean() * 100:.0f}%", help="Standard deviation of daily energy as a share of the average.")

# ------------------------------------------------------------------ 3 forecasts
if not months_sel or not models_sel:
    for t in tabs[2:4]: t.warning("Pick at least one month and one forecaster in the control panel.")
    st.stop()
mkey = tuple(MONTHS[m] for m in months_sel)
res, cap, feats = backtest(fleet, len(raw), H, mkey, tuple(models_sel))
day = res.index.hour.isin(range(7, 18))
A = res.actual[day]


def metr(m):
    e = res[m][day] - A
    return {"Average miss (MW)": e.abs().mean(), "Typical error, RMSE (MW)": np.sqrt((e ** 2).mean()),
            "Error as % of capacity": np.sqrt((e ** 2).mean()) / cap * 100, "Leans (MW, + = too high)": e.mean()}


M = pd.DataFrame({m: metr(m) for m in models_sel}).T
ref = M["Typical error, RMSE (MW)"].get(BASE, M["Typical error, RMSE (MW)"].iloc[0])
M["Better than persistence"] = (1 - M["Typical error, RMSE (MW)"] / ref) * 100
best = M["Typical error, RMSE (MW)"].idxmin()

with tabs[2]:
    st.header(f"How well can we forecast {HTXT}?")
    st.caption(f"Practice-exam months: {', '.join(months_sel)} · judged on daylight hours (7am to 5pm), when solar actually produces.")
    r = M.loc[best]
    if best == BASE:
        st.warning(f"On this setting nothing beat the simple benchmark (typical miss {r['Average miss (MW)']:,.0f} MW).")
    else:
        st.success(f"🏆 **{best}** wins. Its hourly forecast typically misses by **{r['Average miss (MW)']:,.0f} MW** "
                   f"({r['Error as % of capacity']:.1f}% of the fleet's capacity), which is **{r['Better than persistence']:.0f}% better** than the simple benchmark.")
    fmt = {c: "{:,.1f}" for c in M.columns}
    st.dataframe(M.style.format(fmt).highlight_min(subset=["Average miss (MW)", "Typical error, RMSE (MW)", "Error as % of capacity"], color="#cfe9d8")
                 .highlight_max(subset=["Better than persistence"], color="#cfe9d8"))
    st.caption("Lower miss is better. 'Better than persistence' shows how much each forecaster improves on the simple benchmark; negative means worse. "
               "'Leans' shows whether a forecaster tends to guess too high (+) or too low (−).")

    mn = pd.DataFrame({m: (res[m][day] - A).pow(2).groupby(res.index[day].month).mean().pow(.5) / cap * 100 for m in models_sel})
    mn.index = [pd.Timestamp(2006, i, 1).strftime("%b") for i in mn.index]
    show(px.bar(mn, barmode="group", labels={"value": "Typical error (% of capacity)", "index": "Month"}, title="Does accuracy change month to month?"))
    st.caption("Shorter bars are better. Cloudy months are harder for every forecaster.")

    st.subheader("See the forecasts against reality")
    days = sorted(set(res.index.date))
    c1, c2 = st.columns([2, 1])
    start = c1.select_slider("Start date", days, value=days[-7] if len(days) > 7 else days[0])
    span = c2.radio("Window", [3, 7, 14], index=1, horizontal=True, format_func=lambda x: f"{x} days")
    w = res[str(start): str(pd.Timestamp(start) + pd.Timedelta(days=span - 1))]
    fig = go.Figure(go.Scatter(x=w.index, y=w.actual, name="What really happened", line=dict(color="black", width=3)))
    for m in st.multiselect("Forecasters to draw", models_sel, default=[m for m in [BASE, best] if m in models_sel]):
        fig.add_scatter(x=w.index, y=w[m], name=m, mode="lines")
    fig.update_layout(yaxis_title="Fleet output (MW)"); show(fig, 400)
    st.caption("The black line is reality. The closer a coloured line hugs it, the better that forecaster. Watch the cloudy days: that's where they drift apart.")

    st.subheader("How big are the misses?")
    show(px.histogram(pd.DataFrame({m: res[m][day] - A for m in models_sel}), nbins=60, barmode="overlay", opacity=.55,
                      labels={"value": "Forecast minus reality (MW)"}), 320)
    st.caption("Right of zero = forecast was too high (shortfall risk). Left of zero = too low (wasted power). A narrow hump centred on zero is ideal.")

# ------------------------------------------------------------------ 4 money
with tabs[3]:
    st.header("What are the mistakes worth?")
    st.markdown("Every hour, a miss costs money in one of two ways. **Promise too much** and you must buy replacement power at a penalty. "
                "**Promise too little** and the extra power sells for less. Move the sliders to test your own assumptions.")
    c = st.columns(4)
    price = c[0].slider("Electricity price ($/MWh)", 20, 150, 50)
    shm = c[1].slider("Penalty for promising too much (× price)", 1.0, 4.0, 1.5, 0.1)
    sur = c[2].slider("Value lost when output beats the promise (× price)", 0.0, 1.0, 0.3, 0.05)
    conf = c[3].slider("Backup safety level (%)", 80, 99, 95, help="Reserve is sized to cover this share of bad hours.")
    rows = {}
    for m in models_sel:
        e = res[m][day] - A
        short, surp = e.clip(lower=0).sum(), (-e).clip(lower=0).sum()
        cost = short * price * shm + surp * price * sur
        rows[m] = {"Power fell short (MWh)": short, "Surplus power (MWh)": surp, "Imbalance cost ($)": cost,
                   "Cost as % of revenue": cost / (A.sum() * price) * 100,
                   "Backup reserve needed (MW)": e[e > 0].quantile(conf / 100) if (e > 0).any() else 0}
    B = pd.DataFrame(rows).T
    refc = B["Imbalance cost ($)"].get(BASE, B["Imbalance cost ($)"].iloc[0])
    B["Saving vs persistence"] = (1 - B["Imbalance cost ($)"] / refc) * 100
    bb = B["Imbalance cost ($)"].idxmin()
    k = st.columns(3)
    k[0].metric("Cheapest forecaster", bb)
    k[1].metric("Money saved vs the simple benchmark", f"${refc - B.loc[bb, 'Imbalance cost ($)']:,.0f}", help="Over the test months, at these prices.")
    k[2].metric("Backup power to keep ready", f"{B.loc[bb, 'Backup reserve needed (MW)']:,.0f} MW")
    st.dataframe(B.style.format("{:,.1f}").highlight_min(subset=["Imbalance cost ($)", "Backup reserve needed (MW)"], color="#cfe9d8"))
    fig = px.bar(B.reset_index(), x="index", y="Imbalance cost ($)", color="index", title="Imbalance cost over the test months (lower is better)",
                 labels={"index": ""}); fig.update_layout(showlegend=False); show(fig)
    nd = max(len(set(res.index[day].date)), 1)
    st.info(f"💡 If the rest of the year behaved like these test months, **{bb}** would face about **${B.loc[bb, 'Imbalance cost ($)'] / nd * 365 / 1e6:,.0f}M** of imbalance cost per year, "
            f"roughly **{B.loc[bb, 'Cost as % of revenue']:.0f}% of revenue**. Prices and penalty multipliers are assumptions you can change, not market data.")

# ------------------------------------------------------------------ 5 method
with tabs[4]:
    st.header("How it works, in plain English")
    s = st.columns(4)
    for col, n, t, tx in zip(s, "1234", ["Collect", "Make clues", "Let five forecasters compete", "Test honestly"],
                             ["A year of real output from 137 farms, every 10 minutes, added into one fleet and averaged by the hour.",
                              "Turn history into clues: what the fleet produced at the same hour yesterday, last week, and the latest values we know, plus time of day and season.",
                              "From a simple guess up to a neural network, all given the same clues so the comparison is fair.",
                              "A walk-forward practice exam: study only earlier months, predict the next, repeat. No peeking at the answers."]):
        col.markdown(f'<div class="card"><div class="step">{n}</div><b>{t}</b><br>{tx}</div>', unsafe_allow_html=True)

    st.subheader("The five forecasters")
    st.table(pd.DataFrame({"Forecaster": MODELS,
        "In everyday terms": ["Assume the future matches the latest value we know. Tomorrow's 2pm = yesterday's 2pm.",
                              "Average the same hour over the past few days (1, 2, 3 and 7 days back).",
                              "A weighted blend of all the clues. Simple, fast and stable.",
                              "Hundreds of small decision trees, each fixing the previous one's mistakes.",
                              "Layers of simple units that learn patterns in the clues, averaged over 3 runs."],
        "Role": ["Benchmark to beat", "Smarter benchmark", "Statistical model", "Machine learning", "Deep learning"]}).set_index("Forecaster"))

    st.subheader("The clues we give them")
    st.markdown("""Only things we would genuinely know at the moment of the forecast: the **latest hourly values**, output at the **same hour 1, 2 and 7 days ago**,
the **average of the last 24 hours**, the **best output seen at that hour in the last two weeks** (a stand-in for a perfectly clear sky),
and **hour of day and time of year**. We deliberately give **no weather forecast**, so we can measure what history alone can do.""")

    st.subheader("Why the test is honest")
    st.markdown("Like a student who may only study earlier chapters before each exam question, every model is trained on months **before** the month it predicts. "
                "Settings were fixed before testing, so nothing was tuned to flatter the results.")

    st.subheader("⚠️ What this work cannot do (limitations)")
    l = st.columns(2)
    l[0].markdown("""<div class="card"><h4>🌥️ No weather forecast</h4>Cloud cover is the main uncertainty, and history alone cannot see tomorrow's clouds.
That caps day-ahead accuracy for every forecaster, and is why short-horizon forecasts are so much better.</div>""", unsafe_allow_html=True)
    l[1].markdown("""<div class="card"><h4>📅 Only one year of data</h4>The models never see a full seasonal cycle before being tested, and the test covers autumn and winter only.
Results for summer could differ.</div>""", unsafe_allow_html=True)
    l = st.columns(2)
    l[0].markdown("""<div class="card"><h4>💵 Illustrative money numbers</h4>Prices and penalty multipliers are adjustable assumptions, not real market tariffs.</div>""", unsafe_allow_html=True)
    l[1].markdown("""<div class="card"><h4>🏭 One fleet, one place</h4>The findings describe Alabama in 2006. A different region or climate needs its own testing.</div>""", unsafe_allow_html=True)

    st.subheader("What we would do next")
    st.markdown("1. **Add weather forecasts** (cloud cover, irradiance) as clues, the single biggest likely gain.\n"
                "2. **Forecast ranges, not just one number**, so reserve is sized from honest uncertainty.\n"
                "3. **Use several years of data** so models can learn the full seasonal cycle.\n"
                "4. **Try sequence models** (LSTM or temporal convolutional networks) for the next-hour problem.")

    with st.expander("🔬 Technical details for the report"):
        st.markdown(f"""
- **Data:** NREL Solar Power Data for Integration Studies, Alabama 2006, 137 plants × 52,560 ten-minute readings; fleet = sum of plants, hourly mean MW; capacity = {CAP:,.0f} MW.
- **Target:** hourly fleet output scaled to 0–1; metrics computed on daylight hours 07:00–17:00 and reported in MW.
- **Features ({len(feats)}):** `{', '.join(feats)}`.
- **Models:** persistence · seasonal average of lags (H-aligned 1, 2, 3, 7 days) · Ridge (α=1) · HistGradientBoosting (300 iters, lr 0.05, 24 leaves) · MLP (64-32, ReLU, early stopping, 3-seed mean).
- **Validation:** expanding-window walk-forward by month, no leakage (all features lagged by at least the horizon H).
- **Metrics:** MAE, RMSE, RMSE/capacity, skill = 1 − RMSE/RMSE_persistence. Cost = shortfall·price·penalty + surplus·price·loss. Reserve = quantile of positive (forecast − actual) errors.
""")
