"""Visual dashboard for the statistics project.

Reads out/stats.json (written by src/stats_analysis.py) and shows every
required item as a chart with a plain-language conclusion.

Run from the project folder:
    pip install streamlit plotly
    streamlit run src/stats_dashboard.py
"""
import json
import pathlib

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATS_FILE = ROOT / "out" / "stats.json"

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
REGION_ORDER = ["Southeast", "South", "Central-West", "Northeast", "North"]

st.set_page_config(page_title="Olist delivery statistics", layout="wide")


# ----------------------------------------------------------------- helpers
@st.cache_data
def load_stats(modified_time):
    """Load the results. modified_time makes the cache refresh after a re-run."""
    return json.loads(STATS_FILE.read_text())


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"


def p_text(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def show(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.12, x=0))
    st.plotly_chart(fig)


def bar(x, y, x_title="", y_title="", color=BLUE, text=None, horizontal=False):
    if horizontal:
        fig = go.Figure(go.Bar(x=y, y=x, orientation="h", marker_color=color,
                               text=text, textposition="outside"))
        fig.update_layout(xaxis_title=y_title, yaxis_title=x_title)
        fig.update_yaxes(autorange="reversed")
    else:
        fig = go.Figure(go.Bar(x=x, y=y, marker_color=color, text=text,
                               textposition="outside"))
        fig.update_layout(xaxis_title=x_title, yaxis_title=y_title)
    return fig


def question(text):
    st.markdown(f"**Research question:** {text}")


def conclusion(text):
    st.success(f"**Conclusion:** {text}")


# ----------------------------------------------------------------- load
if not STATS_FILE.exists():
    st.error(f"Cannot find {STATS_FILE}. Run `python src/stats_analysis.py` first.")
    st.stop()

R = load_stats(STATS_FILE.stat().st_mtime)

PAGES = ["Overview", "1 Descriptive statistics", "2 Exploratory analysis",
         "3 Distributions", "4 Hypothesis tests", "5 ANOVA", "6 Chi-square",
         "7 Correlation and regression", "8 Time series"]
st.sidebar.title("Olist delivery")
page = st.sidebar.radio("Section", PAGES)
st.sidebar.caption(f"{R['n']:,} delivered orders, Olist Brazilian E-Commerce dataset (Kaggle).")

regions = [r for r in REGION_ORDER if r in R["region"]]


# ----------------------------------------------------------------- overview
if page == "Overview":
    st.title("E-commerce delivery performance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Delivered orders", f"{R['n']:,}")
    c2.metric("Late orders", pct(R["late_rate"]),
              help=f"95% CI {pct(R['late_ci'][0])} to {pct(R['late_ci'][1])}")
    c3.metric("Median delivery time", f"{R['desc']['delivery_days']['median']:.1f} days")
    c4.metric("Mean review score", f"{R['desc']['review_score']['mean']:.2f} / 5")

    left, right = st.columns(2)
    with left:
        st.subheader("Late rate by customer state")
        s = pd.DataFrame(R["state"]).T.sort_values("late", ascending=False)
        fig = bar(s.index, 100 * s["late"], "State", "Late orders (%)")
        fig.update_traces(customdata=s["n"], hovertemplate="%{x}: %{y:.1f}% late<br>%{customdata:,.0f} orders<extra></extra>")
        show(fig)
    with right:
        st.subheader("Late rate by month")
        m = R["monthly"]
        fig = go.Figure(go.Scatter(x=m["m"], y=[100 * v for v in m["late"]], mode="lines+markers",
                                   line=dict(color=BLUE, width=2),
                                   hovertemplate="%{x}: %{y:.1f}% late<extra></extra>"))
        fig.update_layout(xaxis_title="Purchase month", yaxis_title="Late orders (%)")
        fig.update_yaxes(rangemode="tozero")
        show(fig)
    st.caption("An order is late when it arrives on a later calendar day than the promised date.")

# ----------------------------------------------------------------- 1
elif page == PAGES[1]:
    st.title("1 Descriptive statistics")
    question("What does a typical order look like, and how much do orders vary?")
    d = pd.DataFrame(R["desc"]).T[["n", "mean", "median", "sd", "q1", "q3", "max", "skew"]]
    d["n"] = d["n"].astype(int)
    st.dataframe(d.style.format({c: "{:,.2f}" for c in d.columns if c != "n"} | {"n": "{:,}"}))

    st.subheader("By customer region")
    g = pd.DataFrame(R["region"]).T.loc[regions]
    table = pd.DataFrame({
        "Orders": g["n"].astype(int),
        "Mean days": g["mean"].round(1),
        "Median days": g["median"].round(1),
        "SD days": g["sd"].round(1),
        "Late (%)": (100 * g["late"]).round(1),
        "Median promised days": g["promised"].round(1),
        "Median distance (km)": g["dist"].round(0),
    })
    st.dataframe(table)
    conclusion("Delivery time, price and freight are all strongly right-skewed (mean above median), "
               "so medians describe a typical order better than means.")

# ----------------------------------------------------------------- 2
elif page == PAGES[2]:
    st.title("2 Exploratory analysis")
    left, right = st.columns(2)
    with left:
        st.subheader("Histogram of delivery time")
        h = R["hist"]
        mids = [(a + b) / 2 for a, b in zip(h["edges"][:-1], h["edges"][1:])]
        fig = go.Figure(go.Bar(x=mids, y=h["counts"], marker_color=BLUE, width=1.8,
                               hovertemplate="%{x:.0f} days: %{y:,} orders<extra></extra>"))
        fig.update_layout(xaxis_title="Delivery time (days)", yaxis_title="Orders")
        show(fig)
        st.caption(f"{R['over60']:,} orders took more than 60 days and are stacked in the last bar.")
    with right:
        st.subheader("Box plot of delivery time by region")
        fig = go.Figure()
        for r in regions:
            p5, q1, med, q3, p95 = R["box"][r]
            fig.add_trace(go.Box(x=[r], lowerfence=[p5], q1=[q1], median=[med], q3=[q3],
                                 upperfence=[p95], marker_color=BLUE, showlegend=False))
        fig.update_layout(yaxis_title="Delivery time (days)")
        show(fig)
        st.caption("Box: 25th to 75th percentile. Whiskers: 5th and 95th percentile.")

    left, right = st.columns(2)
    with left:
        st.subheader("Correlation heat map (Spearman)")
        sp = R["spearman"]
        fig = go.Figure(go.Heatmap(z=sp["m"], x=sp["cols"], y=sp["cols"], zmin=-1, zmax=1,
                                   colorscale=[[0, "#ec4647"], [0.5, "#efefef"], [1, BLUE]],
                                   text=sp["m"], texttemplate="%{text:.2f}",
                                   hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        show(fig, height=460)
    with right:
        st.subheader("Scatter: distance and delivery time")
        sc = R["scatter"]
        fig = go.Figure(go.Scatter(x=sc["x"], y=sc["y"], mode="markers",
                                   marker=dict(color=BLUE, size=6, opacity=0.5),
                                   hovertemplate="%{x:.0f} km, %{y:.1f} days<extra></extra>"))
        fig.update_layout(xaxis_title="Seller to customer distance (km)", yaxis_title="Delivery time (days)")
        show(fig, height=460)
        st.caption(f"Random sample of {len(sc['x'])} orders.")

    st.subheader("Bar chart: payment type")
    pay = pd.Series(R["payment"]).sort_values(ascending=False)
    show(bar(pay.index, 100 * pay.values, "Payment type", "Share of orders (%)",
             text=[f"{100 * v:.1f}%" for v in pay.values]), height=320)
    conclusion("Delivery time rises with distance and differs clearly between regions. "
               "Outliers are real long deliveries, so they are kept and handled with medians, "
               "a log transform and rank-based tests.")

# ----------------------------------------------------------------- 3
elif page == PAGES[3]:
    st.title("3 Distributions")
    question("Is delivery time normally distributed, and what is the chance an order takes over 30 days?")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Q-Q plot against the normal distribution")
        q = R["qq"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=q["theory"], y=q["theory"], mode="lines", name="Perfectly normal",
                                 line=dict(color=GREY, dash="dash", width=1.5)))
        fig.add_trace(go.Scatter(x=q["theory"], y=q["raw"], mode="markers", name="Delivery days",
                                 marker=dict(color=ORANGE, size=7)))
        fig.add_trace(go.Scatter(x=q["theory"], y=q["log"], mode="markers", name="log(delivery days)",
                                 marker=dict(color=BLUE, size=7, symbol="diamond")))
        fig.update_layout(xaxis_title="Theoretical normal quantile", yaxis_title="Standardised sample quantile")
        show(fig, height=440)
    with right:
        st.subheader("Shapiro-Wilk (sample of 5,000)")
        st.dataframe(pd.DataFrame({
            "W": [R["shapiro_raw"][0], R["shapiro_log"][0]],
            "p-value": [p_text(R["shapiro_raw"][1]), p_text(R["shapiro_log"][1])],
        }, index=["Delivery days", "log(delivery days)"]).style.format({"W": "{:.4f}"}))
        st.caption("Both reject normality, which is expected with 5,000 points. W close to 1 and the "
                   "Q-Q plot show that the log version is close to normal; the raw version is not.")

    st.subheader("Probability questions")
    a, b = st.columns(2)
    with a:
        st.markdown("**P(delivery takes more than 30 days)**")
        p = R["p_gt30"]
        labels = ["Actual data", "Log-normal model", "Normal model"]
        vals = [p["actual"], p["lognormal"], p["normal"]]
        show(bar(labels, [100 * v for v in vals], "", "Probability (%)", text=[pct(v, 2) for v in vals]), height=320)
    with b:
        st.markdown("**In a batch of 20 orders (binomial)**")
        bn = R["binom"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Expected late", f"{bn['expected']:.2f}")
        m2.metric("P(at least 1 late)", pct(bn["p_any"]))
        m3.metric("P(3 or more late)", pct(bn["p_3plus"]))
    conclusion("Delivery time is not normal but is close to log-normal. The log-normal model gives "
               f"{pct(R['p_gt30']['lognormal'])} for a delivery over 30 days, near the observed "
               f"{pct(R['p_gt30']['actual'])}; the normal model underestimates it.")

# ----------------------------------------------------------------- 4
elif page == PAGES[4]:
    st.title("4 Hypothesis tests")
    st.header("Test 1: late delivery and review score")
    question("Do late orders receive lower review scores than on-time orders?")
    t = R["t_review"]
    st.markdown("H0: the review score distribution is the same for late and on-time orders. "
                "H1: it differs. alpha = 0.05. Scores are ordinal and skewed, so the main test is "
                "Mann-Whitney U, with Welch's t-test for the confidence interval.")
    left, right = st.columns([3, 2])
    with left:
        stars = ["1", "2", "3", "4", "5"]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=stars, y=[100 * v for v in R["review_dist"]["on"]], name="On time", marker_color=BLUE))
        fig.add_trace(go.Bar(x=stars, y=[100 * v for v in R["review_dist"]["late"]], name="Late", marker_color=ORANGE))
        fig.update_layout(barmode="group", xaxis_title="Review score (stars)", yaxis_title="Share of orders (%)")
        fig.update_traces(hovertemplate="%{x} stars: %{y:.1f}%<extra>%{fullData.name}</extra>")
        show(fig)
    with right:
        m1, m2 = st.columns(2)
        m1.metric("Mean score, on time", f"{t['mean_on']:.2f}", help=f"n = {t['n_on']:,}")
        m2.metric("Mean score, late", f"{t['mean_late']:.2f}", help=f"n = {t['n_late']:,}")
        st.dataframe(pd.DataFrame({"Value": [
            f"{t['U']:,.0f}", p_text(t["pU"]), f"{t['rank_biserial']:.2f}",
            f"{t['welch_t']:.1f}", p_text(t["welch_p"]),
            f"{t['ci'][0]:.2f} to {t['ci'][1]:.2f}"]},
            index=["Mann-Whitney U", "p-value", "Rank-biserial effect size", "Welch t", "Welch p-value",
                   "95% CI of difference (stars)"]))
    conclusion(f"Reject H0. Late orders score about {abs(t['mean_late'] - t['mean_on']):.1f} stars lower "
               "on average, a large effect.")

    st.header("Test 2: same state or different state")
    question("Are orders shipped to a different state late more often than orders within one state?")
    s = R["t_state"]
    st.markdown("H0: the late rate is equal in both groups. H1: it differs. alpha = 0.05. Two-proportion z-test.")
    left, right = st.columns([3, 2])
    with left:
        vals = [s["late_same"], s["late_diff"]]
        show(bar(["Same state", "Different state"], [100 * v for v in vals], "", "Late orders (%)",
                 text=[pct(v) for v in vals]), height=320)
    with right:
        st.dataframe(pd.DataFrame({"Value": [
            f"{s['n_same']:,}", f"{s['n_diff']:,}", f"{s['z']:.1f}", p_text(s["p"]),
            f"{100 * s['ci'][0]:.1f} to {100 * s['ci'][1]:.1f}",
            f"{s['med_same']:.1f}", f"{s['med_diff']:.1f}"]},
            index=["Orders, same state", "Orders, different state", "z", "p-value",
                   "95% CI of difference (percentage points)", "Median days, same state",
                   "Median days, different state"]))
    conclusion(f"Reject H0. Cross-state orders are late {pct(s['late_diff'])} of the time against "
               f"{pct(s['late_same'])} within a state.")

# ----------------------------------------------------------------- 5
elif page == PAGES[5]:
    st.title("5 One-way ANOVA")
    question("Does mean delivery time differ between the five customer regions?")
    a = R["anova"]
    st.markdown("H0: mean log(delivery days) is equal in all regions. H1: at least one differs. alpha = 0.05. "
                "The log is used because raw delivery time is strongly skewed.")
    left, right = st.columns([3, 2])
    with left:
        gm = [a["geo_mean"][r] for r in regions]
        show(bar(regions, gm, "Customer region", "Typical delivery time (days, geometric mean)",
                 text=[f"{v:.1f}" for v in gm]))
    with right:
        st.dataframe(pd.DataFrame({"Value": [
            f"{a['F']:,.0f}", p_text(a["p"]),
            f"{a['levene'][0]:.0f} (p {p_text(a['levene'][1])})",
            f"{a['welch_F']:,.0f}", p_text(a["welch_p"]),
            f"{a['kruskal'][0]:,.0f} (p {p_text(a['kruskal'][1])})",
            f"{a['eta2']:.3f}"]},
            index=["Classic F", "p-value", "Levene test (equal variances)", "Welch F", "Welch p-value",
                   "Kruskal-Wallis H", "Effect size (eta squared)"]))
        st.caption("Levene rejects equal variances, so the Welch ANOVA is the one to report, "
                   "with Games-Howell as the post-hoc test.")

    st.subheader("Post-hoc comparisons")
    gh = {(x["a"], x["b"]): x["p"] for x in R["games_howell"]}
    rows = [{"Pair": f"{x['a']} vs {x['b']}",
             "Ratio of typical days": round(x["ratio"], 2),
             "95% CI low": round(x["lo"], 2), "95% CI high": round(x["hi"], 2),
             "Tukey p": p_text(x["p"]),
             "Games-Howell p": p_text(gh[(x["a"], x["b"])]),
             "Different?": "Yes" if x["reject"] else "No"} for x in a["tukey"]]
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("Ratio = second region divided by first. 1.51 means the second region takes 51% longer.")
    conclusion(f"Reject H0. Every pair of regions differs. Region explains about {pct(a['eta2'], 0)} of the "
               "variation in delivery time, with the North and Northeast taking roughly twice as long as the Southeast.")

# ----------------------------------------------------------------- 6
elif page == PAGES[6]:
    st.title("6 Chi-square test of independence")
    question("Is being late related to the customer's region?")
    c = R["chi"]
    st.markdown("H0: lateness is independent of region. H1: they are related. alpha = 0.05.")
    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=c["rows"], y=[r[1] for r in c["expected"]], name="Expected if independent", marker_color=GREY))
        fig.add_trace(go.Bar(x=c["rows"], y=[r[1] for r in c["table"]], name="Observed", marker_color=BLUE))
        fig.update_layout(barmode="group", xaxis_title="Customer region", yaxis_title="Late orders")
        fig.update_traces(hovertemplate="%{x}: %{y:,.0f}<extra>%{fullData.name}</extra>")
        show(fig)
    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("Chi-square", f"{c['chi2']:.0f}", help=f"df = {c['dof']}")
        m2.metric("p-value", p_text(c["p"]))
        m3.metric("Cramér's V", f"{c['V']:.3f}")
        st.caption(f"Smallest expected count is {c['min_expected']:.0f}, well above 5, so the test is valid.")

    st.subheader("Observed and expected counts")
    st.dataframe(pd.DataFrame({
        "On time (observed)": [r[0] for r in c["table"]],
        "On time (expected)": [r[0] for r in c["expected"]],
        "Late (observed)": [r[1] for r in c["table"]],
        "Late (expected)": [r[1] for r in c["expected"]],
        "Adjusted residual (late)": [c["adj_resid"][r] for r in c["rows"]],
    }, index=c["rows"]))
    st.caption("Adjusted residual above +2 means more late orders than expected; below -2 means fewer.")
    conclusion(f"Reject H0, but the relationship is weak (Cramér's V = {c['V']:.2f}). The Northeast has far "
               "more late orders than expected; the Southeast has fewer.")

# ----------------------------------------------------------------- 7
elif page == PAGES[7]:
    st.title("7 Correlation and regression")
    question("How strongly does distance drive delivery time, and what else matters?")
    o = R["ols"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Spearman correlation, distance and days", f"{R['r_dist'][0]:.2f}")
    m2.metric("Pearson, distance and log(days)", f"{R['pearson_dist_log'][0]:.2f}")
    m3.metric("Regression R squared", f"{o['r2']:.3f}", help=f"n = {o['n']:,}")

    left, right = st.columns(2)
    with left:
        st.subheader("Median delivery time by distance band")
        b = R["dist_bins"]
        los = [max(x["lo"], 0) for x in b]
        labels = [f"{int(lo)}+" for lo in los]
        fig = go.Figure(go.Scatter(x=labels, y=[x["med"] for x in b], mode="lines+markers",
                                   line=dict(color=BLUE, width=2), marker=dict(size=8),
                                   customdata=[x["n"] for x in b],
                                   hovertemplate="%{x} km: %{y:.1f} days<br>%{customdata:,} orders<extra></extra>"))
        fig.update_layout(xaxis_title="Distance band (km, lower edge)", yaxis_title="Median delivery time (days)")
        fig.update_yaxes(rangemode="tozero")
        show(fig)
    with right:
        st.subheader("Effect of each predictor on delivery time")
        names = {"dist100": "Each extra 100 km", "same": "Same state (vs different)",
                 "log_freight": "Freight (per 1 log unit)", "log_weight": "Weight (per 1 log unit)",
                 "log_price": "Price (per 1 log unit)"}
        keys = [k for k in names if k in o["coef"]]
        est = [o["coef"][k]["pct"] for k in keys]
        fig = go.Figure(go.Scatter(
            x=est, y=[names[k] for k in keys], mode="markers", marker=dict(color=BLUE, size=10),
            error_x=dict(type="data", symmetric=False,
                         array=[o["coef"][k]["hi"] - o["coef"][k]["pct"] for k in keys],
                         arrayminus=[o["coef"][k]["pct"] - o["coef"][k]["lo"] for k in keys]),
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>"))
        fig.add_vline(x=0, line_color=GREY, line_width=1)
        fig.update_layout(xaxis_title="Change in delivery time (%)")
        fig.update_yaxes(autorange="reversed")
        show(fig)

    st.subheader("Regression table")
    st.markdown("Model: `log(delivery days) ~ distance + same state + log freight + log weight + log price`, "
                "robust (HC3) standard errors.")
    st.dataframe(pd.DataFrame([{
        "Predictor": names.get(k, k), "Coefficient": round(v["b"], 4), "Effect (%)": round(v["pct"], 1),
        "95% CI low (%)": round(v["lo"], 1), "95% CI high (%)": round(v["hi"], 1), "p-value": p_text(v["p"]),
        "VIF": round(o["vif"][k], 2) if k in o["vif"] else None}
        for k, v in o["coef"].items() if k != "Intercept"]), hide_index=True)
    conclusion(f"Distance has a moderate positive relationship with delivery time. Each extra 100 km adds about "
               f"{o['coef']['dist100']['pct']:.1f}%, and same-state orders are about "
               f"{abs(o['coef']['same']['pct']):.0f}% faster. The model explains {pct(o['r2'], 0)} of the variation, "
               "so most of it comes from things not in the data.")

# ----------------------------------------------------------------- 8
elif page == PAGES[8]:
    st.title("8 Time series")
    question("How does daily order volume change over time, and can the next four weeks be forecast?")
    t = R["ts"]
    st.subheader("Orders per week (trend)")
    w = t["weekly"]
    fig = go.Figure(go.Scatter(x=w["dates"], y=w["y"], mode="lines", line=dict(color=BLUE, width=2),
                               hovertemplate="Week ending %{x}: %{y:,.0f} orders<extra></extra>"))
    fig.update_layout(xaxis_title="Week", yaxis_title="Orders")
    fig.update_yaxes(rangemode="tozero")
    show(fig, height=320)
    st.caption(f"Busiest single day: {t['peak'][0]} with {t['peak'][1]:,.0f} orders (Black Friday).")

    left, right = st.columns(2)
    with left:
        st.subheader("Weekly seasonality")
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        show(bar(days, t["dow"], "Day of week", "Mean orders per day", text=[f"{v:.0f}" for v in t["dow"]]), height=340)
        m1, m2 = st.columns(2)
        m1.metric("Trend strength", f"{t['strength_trend']:.2f}")
        m2.metric("Seasonal strength", f"{t['strength_season']:.2f}")
        st.caption("From an STL decomposition with a 7-day period. 0 = none, 1 = very strong.")
    with right:
        st.subheader("28-day forecast against actual")
        te = t["test"]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=te["dates"], y=te["actual"], mode="lines+markers", name="Actual",
                                 line=dict(color=BLUE, width=2)))
        fig.add_trace(go.Scatter(x=te["dates"], y=te["fc"], mode="lines+markers", name="Holt-Winters forecast",
                                 line=dict(color=ORANGE, width=2, dash="dash"), marker=dict(symbol="diamond")))
        fig.update_layout(xaxis_title="Date", yaxis_title="Orders per day", hovermode="x unified")
        fig.update_yaxes(rangemode="tozero")
        show(fig, height=340)
        st.dataframe(pd.DataFrame({
            "MAE (orders)": [t[k]["mae"] for k in ("hw", "naive", "avg")],
            "MAPE (%)": [t[k]["mape"] for k in ("hw", "naive", "avg")],
            "RMSE (orders)": [t[k]["rmse"] for k in ("hw", "naive", "avg")],
        }, index=["Holt-Winters", "Repeat last week", "Last 28-day average"]).style.format("{:.1f}"))
    conclusion(f"Orders grow strongly through 2017 and dip at weekends. Holt-Winters forecasts the last 28 days "
               f"with {t['hw']['mape']:.1f}% error, about half the error of the two simple baselines.")
