import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Danish Demand AI",
    page_icon="⚡",
    layout="wide"
)

# ============================================================
# PREMIUM INTERFACE
# ============================================================

st.markdown("""
<style>

.stApp {
    background: radial-gradient(
        ellipse at 85% 0%,
        #102e50 0%,
        #081525 40%,
        #060e1b 85%
    );
    color: #eaf4ff;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp p,
.stApp label {
    color: #eaf4ff;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Metric cards */

[data-testid="stMetric"] {
    background: linear-gradient(145deg,#102740,#0a192b);
    border: 1px solid #244764;
    border-radius: 20px;
    padding: 22px;
    box-shadow: 0 12px 30px #0003;
    transition: all .3s ease;
}

[data-testid="stMetric"]:hover {
    border-color: #42d9ff;
    box-shadow: 0 0 25px #42d9ff25;
    transform: translateY(-3px);
}

[data-testid="stMetricValue"] {
    color: #bcecff;
    font-weight: 700;
    font-size: clamp(1.35rem,3vw,2.4rem);
}

[data-testid="stMetricLabel"] p {
    color: #a7bed7;
}

/* Premium buttons */

.stButton button {
    background: linear-gradient(100deg,#1765df,#008bcb);
    color: white;
    border: 1px solid #54c9ff;
    border-radius: 14px;
    padding: .8rem 1.6rem;
    font-weight: 700;
    box-shadow: 0 0 24px #008bcb40;
    transition: all .25s ease;
}

.stButton button:hover {
    color: white;
    border-color: #a6f2ff;
    box-shadow: 0 0 28px #34cfff66;
    transform: translateY(-2px);
}

/* Navigation */

[role="tablist"] {
    display: flex !important;
    gap: 14px !important;
    background: linear-gradient(145deg,#10243b,#0a192b) !important;
    padding: 10px !important;
    border-radius: 20px !important;
    border: 1px solid #244764 !important;
    margin-bottom: 25px !important;
    width: fit-content !important;
}

[role="tab"] {
    background: #142b45 !important;
    border: 1px solid #294d70 !important;
    border-radius: 14px !important;
    padding: 14px 28px !important;
    min-height: 55px !important;
    transition: all .3s ease !important;
}

[role="tab"] p,
[role="tab"] span {
    color: #b6cce3 !important;
    font-size: 17px !important;
    font-weight: 600 !important;
}

[role="tab"]:hover {
    background: #1b4165 !important;
    border-color: #52d9ff !important;
    box-shadow: 0 0 20px #38bdf844 !important;
}

[role="tab"][aria-selected="true"] {
    background: linear-gradient(
        135deg,#1559d6,#0284c7,#0891b2
    ) !important;
    border: 1px solid #67e8f9 !important;
    box-shadow: 0 0 20px #0ea5e955 !important;
}

[role="tab"][aria-selected="true"] p,
[role="tab"][aria-selected="true"] span {
    color: white !important;
}

[data-baseweb="tab-highlight"],
[data-baseweb="tab-border"],
[data-testid="stTabHighlight"],
[data-testid="stTabBorder"] {
    display: none !important;
}

/* Hero banner */

.hero {
    position: relative;
    overflow: hidden;
    isolation: isolate;
    min-height: 310px;
    border: 1px solid #285577;
    border-radius: 26px;
    background: linear-gradient(
        110deg,#0b2038 5%,#102e50 60%,#0b4965 100%
    );
    box-shadow: 0 18px 50px #0004;
    display: flex;
    align-items: center;
    padding: 35px;
    margin-bottom: 20px;
}

.hero-copy {
    position: relative;
    z-index: 2;
    max-width: 62%;
}

.hero-kicker {
    color: #76e4ff;
    letter-spacing: 3px;
    font-size: 12px;
    font-weight: 800;
}

.hero-heading {
    font-size: clamp(30px,5vw,65px);
    font-weight: 800;
    line-height: 1.04;
    letter-spacing: -2px;
    color: #f1f8ff;
    margin: 15px 0;
}

.hero-desc {
    font-size: 17px;
    color: #b9d1e8;
    max-width: 490px;
    line-height: 1.6;
}

.hero-art {
    position: absolute;
    inset: 0 0 0 auto;
    width: 58%;
    height: 100%;
    z-index: 0;
}

.hero-shade {
    position: absolute;
    inset: 0;
    background: linear-gradient(
        90deg,#0b2038 12%,#0b2038d0 38%,transparent 75%
    );
    z-index: 1;
    pointer-events: none;
}

/* Wind turbine animation */

.rotor {
    transform-box: view-box;
    animation: spin 8s linear infinite;
}

.rotor-fast {
    animation-duration: 5s;
}

.rotor-slow {
    animation-duration: 11s;
}

@keyframes spin {
    to {
        transform: rotate(360deg);
    }
}

/* Electricity flow animation */

.energy-flow {
    stroke-dasharray: 8 22;
    animation: flow 8s linear infinite;
}

@keyframes flow {
    to {
        stroke-dashoffset: -240;
    }
}

/* Main ensemble prediction card */

.ensemble-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        120deg,#102d4b,#104c70,#0c304b
    );
    border: 1px solid #42d9ff;
    border-radius: 25px;
    padding: 32px;
    margin: 20px 0;
    box-shadow: 0 0 35px #0ea5e925;
}

.ensemble-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: -100%;
    width: 70%;
    height: 100%;
    background: linear-gradient(
        90deg,transparent,#ffffff0d,transparent
    );
    animation: shine 7s infinite;
    pointer-events: none;
}

@keyframes shine {
    0% {left: -100%;}
    50%,100% {left: 140%;}
}

.ensemble-label {
    color: #8feaff;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 3px;
}

.ensemble-value {
    color: #e9faff;
    font-size: clamp(36px,6vw,72px);
    font-weight: 800;
    margin: 12px 0;
    text-shadow: 0 0 25px #42d9ff40;
}

.ensemble-unit {
    font-size: 23px;
    color: #a8d7f0;
}

.ensemble-description {
    font-size: 16px;
    color: #b9d1e8;
}

.ensemble-divider {
    height: 1px;
    background: #ffffff25;
    margin: 22px 0;
}

.ensemble-details {
    display: flex;
    gap: 25px;
    flex-wrap: wrap;
    justify-content: space-between;
}

.detail-label {
    color: #9abbd4;
    font-size: 13px;
}

.detail-value {
    color: #eaf8ff;
    font-size: 20px;
    font-weight: 700;
    margin-top: 5px;
}

/* Seasonal information card */

.season-card {
    background: linear-gradient(135deg,#102740,#0a192b);
    border: 1px solid #244764;
    border-radius: 20px;
    padding: 22px;
    margin-top: 15px;
    margin-bottom: 15px;
}

.season-title {
    color: #8feaff;
    font-size: 19px;
    font-weight: 700;
}

.season-desc {
    color: #a7bed7;
    font-size: 15px;
    margin-top: 10px;
}

/* Reliability indicators */

.reliability-card {
    background: linear-gradient(145deg,#102740,#0a192b);
    border: 1px solid #244764;
    border-radius: 20px;
    padding: 25px;
    margin: 16px 0;
}

.reliability-row {
    display: flex;
    justify-content: space-between;
    color: #c4d9ee;
    margin-top: 15px;
    margin-bottom: 8px;
}

.reliability-track {
    background: #071525;
    height: 10px;
    border-radius: 20px;
    overflow: hidden;
}

.reliability-fill {
    height: 100%;
    background: linear-gradient(90deg,#1765df,#42d9ff);
    border-radius: 20px;
    box-shadow: 0 0 15px #42d9ff55;
}

[data-testid="stDataFrame"] {
    border: 1px solid #244764;
    border-radius: 14px;
}

@media(max-width:650px) {
    .hero {
        padding: 24px;
        min-height: 250px;
    }

    .hero-copy {
        max-width: 90%;
    }

    .hero-art {
        width: 85%;
        opacity: .55;
    }

    .hero-desc {
        font-size: 14px;
    }

    [role="tab"] {
        padding: 10px !important;
    }

    [role="tab"] p,
    [role="tab"] span {
        font-size: 13px !important;
    }
}

@media(prefers-reduced-motion:reduce) {
    .rotor,
    .energy-flow,
    .ensemble-card::before {
        animation: none;
    }
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# ANIMATED ENERGY BANNER
# ============================================================

st.markdown("""
<div class="hero">
<div class="hero-art">

<svg viewBox="0 0 650 320"
     width="100%"
     height="100%"
     preserveAspectRatio="xMidYMid slice"
     xmlns="http://www.w3.org/2000/svg">

<defs>

<linearGradient id="sea" x2="0" y2="1">
    <stop stop-color="#1b6582"/>
    <stop offset="1" stop-color="#081c35"/>
</linearGradient>

<radialGradient id="glow">
    <stop stop-color="#8cefff" stop-opacity=".65"/>
    <stop offset="1" stop-color="#42bfff" stop-opacity="0"/>
</radialGradient>

<g id="blades"
   fill="#d5f6ff"
   stroke="#8ed8f4"
   stroke-width=".6">

    <path d="M-3 -4 Q-12 -22 -5 -89 Q1 -104 5 -86 L5 -10 Z"/>

    <path d="M-3 -4 Q-12 -22 -5 -89 Q1 -104 5 -86 L5 -10 Z"
          transform="rotate(120)"/>

    <path d="M-3 -4 Q-12 -22 -5 -89 Q1 -104 5 -86 L5 -10 Z"
          transform="rotate(240)"/>

    <circle r="5" fill="#f4ffff"/>

</g>

</defs>

<circle cx="505" cy="100" r="145" fill="url(#glow)"/>

<circle cx="505" cy="100" r="53"
        fill="#85d6ee" opacity=".14"/>

<path d="M0 235 Q120 205 240 235 T480 226 T720 228 V320 H0Z"
      fill="url(#sea)"/>

<g stroke="#60ccf2" opacity=".24" fill="none">
    <path d="M0 253 Q100 235 220 257 T450 252 T690 247"/>
    <path d="M0 280 Q160 260 290 280 T650 275"/>
    <path d="M0 300 Q160 280 350 300 T650 290"/>
</g>

<g transform="translate(310 140) scale(.52)">
    <path d="M-5 0 L-8 168 H8 L5 0Z" fill="#75a9c5"/>
    <g class="rotor rotor-slow"
       style="transform-origin:0px 0px">
        <use href="#blades"/>
    </g>
</g>

<g transform="translate(590 155) scale(.48)">
    <path d="M-5 0 L-8 168 H8 L5 0Z" fill="#75a9c5"/>
    <g class="rotor rotor-fast"
       style="transform-origin:0px 0px">
        <use href="#blades"/>
    </g>
</g>

<g transform="translate(450 120) scale(.95)">
    <path d="M-5 0 L-9 176 H9 L5 0Z" fill="#c4e7f7"/>
    <g class="rotor"
       style="transform-origin:0px 0px">
        <use href="#blades"/>
    </g>
</g>

<g fill="none"
   stroke="#59dfff"
   stroke-width="1.7"
   opacity=".65">

    <path class="energy-flow"
          d="M0 290 Q250 150 650 265"/>

    <path class="energy-flow"
          d="M0 315 Q300 215 650 305"/>

</g>

</svg>

</div>

<div class="hero-shade"></div>

<div class="hero-copy">

    <div class="hero-kicker">
        ENERGY INTELLIGENCE / DK2
    </div>

    <div class="hero-heading">
        Danish<br>Demand AI
    </div>

    <div class="hero-desc">
        Weather-aware electricity demand forecasting
        for Eastern Denmark.<br>
        Hybrid Machine Learning &amp; Deep Learning.<br><br>
        Powered by Marinescu Mihnea-Ionut.
    </div>

</div>

</div>
""".replace("\n", ""), unsafe_allow_html=True)


# ============================================================
# MODEL CONFIGURATION
# ============================================================

@st.cache_data(ttl=900, show_spinner=False)
def get_forecast(origin_hour):

    from forecasting import generate_forecast

    return generate_forecast()


def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c4d9ee"),
        margin=dict(l=20, r=20, t=55, b=20),
        legend=dict(
            orientation="h",
            y=-0.2
        )
    )

    fig.update_xaxes(gridcolor="#19354e")
    fig.update_yaxes(gridcolor="#19354e")

    return fig


@st.cache_data
def load_evaluation():

    metrics = pd.read_csv(
        BASE_DIR / "model_metrics.csv",
        index_col=0
    ).sort_values("MAE")

    data = pd.read_csv(
        BASE_DIR / "forecast_results.csv"
    )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"], utc=True
    ).dt.tz_convert("Europe/Copenhagen")

    return metrics, data


# ============================================================
# NAVIGATION
# ============================================================

live, evaluation, methodology = st.tabs([
    "⚡ Live forecast",
    "📊 Model evaluation",
    "🧠 AI methodology"
])


# ============================================================
# LIVE FORECAST
# ============================================================

with live:

    st.header("Electricity demand · 48 hours ahead")

    st.caption(
        "AI-powered forecasting for a single hourly "
        "interval in Eastern Denmark."
    )

    if st.button(
        "⚡ Generate live forecast",
        type="primary"
    ):

        try:

            with st.spinner(
                "Retrieving weather data and running AI models..."
            ):

                origin_hour = str(
                    pd.Timestamp.now(
                        tz="UTC"
                    ).floor("h")
                )

                st.session_state["demand_forecast"] = (
                    get_forecast(origin_hour)
                )

        except Exception as exc:

            st.error(f"Forecast unavailable: {exc}")

    if "demand_forecast" in st.session_state:

        f = st.session_state["demand_forecast"]

        st.info(
            f"Forecast target: "
            f"{f['target']:%d %B %Y · %H:%M} "
            f"(Copenhagen time)"
        )

        st.caption(
            f"Forecast origin: "
            f"{f['origin']:%d %B %Y · %H:%M}"
        )

        # Main hybrid prediction

        st.markdown(f"""
        <div class="ensemble-card">

            <div class="ensemble-label">
                ⚡ HYBRID AI FORECAST
            </div>

            <div class="ensemble-value">
                {f['hour_aware_ensemble']:,.1f}
                <span class="ensemble-unit">MWh</span>
            </div>

            <div class="ensemble-description">
                Hour-Aware XGBoost–LSTM Ensemble
            </div>

            <div class="ensemble-divider"></div>

            <div class="ensemble-details">

                <div>
                    <div class="detail-label">
                        Forecast horizon
                    </div>
                    <div class="detail-value">
                        48 hours
                    </div>
                </div>

                <div>
                    <div class="detail-label">
                        XGBoost weight
                    </div>
                    <div class="detail-value">
                        {f['ensemble_weight']:.1%}
                    </div>
                </div>

                <div>
                    <div class="detail-label">
                        LSTM weight
                    </div>
                    <div class="detail-value">
                        {1-f['ensemble_weight']:.1%}
                    </div>
                </div>

                <div>
                    <div class="detail-label">
                        Season
                    </div>
                    <div class="detail-value">
                        {f['season']}
                    </div>
                </div>

            </div>

        </div>
        """.replace("\n", ""), unsafe_allow_html=True)

        # Individual models

        st.subheader("Individual AI models")

        a, b = st.columns(2)

        a.metric(
            "XGBoost · corrected",
            f"{f['xgboost']:,.1f} MWh"
        )

        b.metric(
            "LSTM · corrected",
            f"{f['lstm']:,.1f} MWh"
        )

        # Ensemble comparisons

        st.subheader("Ensemble predictions")

        a, b = st.columns(2)

        a.metric(
            "Weighted ensemble",
            f"{f['ensemble']:,.1f} MWh"
        )

        b.metric(
            "Seasonal ensemble",
            f"{f['seasonal_ensemble']:,.1f} MWh",
            delta=f"{(f['seasonal_factor']-1)*100:+.1f}% adjustment",
            delta_color="off"
        )

        # Seasonal adjustment

        season_icons = {
            "Winter": "❄️",
            "Spring": "🌱",
            "Summer": "☀️",
            "Autumn": "🍂"
        }

        icon = season_icons[f["season"]]

        if f["season"] != "Summer":

            adjustment_text = (
                "Summer-specific corrections are inactive. "
                "The seasonal model uses the standard weighted ensemble."
            )

        elif f["seasonal_factor"] > 1:

            adjustment_text = (
                "Summer peak-hour adjustment active: "
                "+7% between 12:00 and 18:00."
            )

        elif f["seasonal_factor"] < 1:

            adjustment_text = (
                "Summer nighttime adjustment active: "
                "-3.5% between 02:00 and 05:00."
            )

        else:

            adjustment_text = (
                "Summer mode active. No additional "
                "adjustment at the forecast target hour."
            )

        st.markdown(f"""
        <div class="season-card">

            <div class="season-title">
                {icon} {f['season']} forecasting mode
            </div>

            <div class="season-desc">
                {adjustment_text}
            </div>

        </div>
        """.replace("\n", ""), unsafe_allow_html=True)

        # Weather

        st.subheader("Expected weather conditions")

        a, b, c = st.columns(3)

        a.metric(
            "🌡 Regional temperature",
            f"{f['temperature']:.1f} °C"
        )

        b.metric(
            "💨 Regional wind speed",
            f"{f['wind_speed']:.1f} m/s"
        )

        c.metric(
            "Model difference",
            f"{abs(f['xgboost'] - f['lstm']):.1f} MWh"
        )

        st.caption(
            "The seasonal ensemble is experimental. "
            "Historical accuracy does not guarantee "
            "equivalent live performance."
        )

    else:

        st.info(
            "Generate a forecast to retrieve current weather "
            "projections and estimate electricity demand."
        )


# ============================================================
# MODEL EVALUATION
# ============================================================

with evaluation:

    st.header("Historical model performance")

    try:

        metrics, data = load_evaluation()

        main_model = "Hour-Aware Ensemble"

        best = metrics.loc[main_model]

        st.caption(
            f"Reference forecasting model: {main_model}"
        )

        a, b, c, d = st.columns(4)

        a.metric(
            "MAE",
            f"{best['MAE']:.2f} MWh"
        )

        b.metric(
            "RMSE",
            f"{best['RMSE']:.2f} MWh"
        )

        c.metric(
            "MAPE",
            f"{best['MAPE (%)']:.2f}%"
        )

        d.metric(
            "R²",
            f"{best['R2']:.4f}"
        )

        # Historical improvement over baseline

        baseline_mae = metrics.loc[
            "Historical Average", "MAE"
        ]

        improvement = 100 * (
            1 - best["MAE"] / baseline_mae
        )

        st.success(
            f"{improvement:.2f}% reduction in MAE "
            f"compared with the historical average baseline."
        )

        # Model performance comparison

        st.subheader("Forecast accuracy")

        metric = st.selectbox(
            "Evaluation metric",
            ["MAE", "RMSE", "MAPE (%)", "R2", "Bias"]
        )

        if metric == "Bias":

            ranked = metrics.loc[
                metrics[metric].abs().sort_values().index
            ]

        else:

            ranked = metrics.sort_values(
                metric,
                ascending=metric != "R2"
            )

        colors = [

            "#42d9ff"
            if name == "Hour-Aware Ensemble"

            else "#a78bfa"
            if name == "Seasonal Hour-Aware Ensemble"

            else "#2678bc"
            if "Ensemble" in name

            else "#64748b"

            for name in ranked.index

        ]

        fig = go.Figure(

            go.Bar(
                x=ranked[metric],
                y=ranked.index,
                orientation="h",
                marker_color=colors,
                text=[
                    f"{v:.3f}"
                    for v in ranked[metric]
                ],
                textposition="auto"
            )

        )

        fig.update_layout(
            title=f"Model comparison · {metric}",
            yaxis=dict(autorange="reversed"),
            height=460
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.dataframe(
            metrics.round(4),
            use_container_width=True
        )

        # Historical predictions

        st.subheader("Actual vs predicted consumption")

        names = {
            "historical_average": "Historical average",
            "xgboost": "XGBoost",
            "lstm": "LSTM",
            "xgboost_corrected": "XGBoost corrected",
            "lstm_corrected": "LSTM corrected",
            "ensemble": "Weighted ensemble",
            "hour_aware_ensemble": "Hour-Aware Ensemble",
            "seasonal_ensemble": "Seasonal Ensemble",
            "double_ensemble": "Double Hour-Aware Ensemble"
        }

        available = [
            k for k in names
            if k in data.columns
        ]

        selected = st.multiselect(
            "Select forecasting models",
            available,
            default=[
                k for k in [
                    "hour_aware_ensemble",
                    "seasonal_ensemble"
                ]
                if k in available
            ],
            format_func=names.get
        )

        months = sorted(
            data["timestamp"]
            .dt.strftime("%Y-%m")
            .unique()
        )

        selected_month = st.selectbox(
            "Select evaluation month",
            ["All months"] + months
        )

        if selected_month == "All months":

            filtered = data

        else:

            filtered = data[
                data["timestamp"]
                .dt.strftime("%Y-%m") == selected_month
            ]

        days = st.slider(
            "Number of days",
            1, 30, 7
        )

        max_start = max(
            0, len(filtered) - days * 24
        )

        start = (

            st.slider(
                "Starting hour",
                0,
                max_start,
                0
            )

            if max_start else 0
        )

        subset = filtered.iloc[
            start:start + days * 24
        ]

        palette = {
            "historical_average": "#94a3b8",
            "xgboost": "#f59e0b",
            "lstm": "#f472b6",
            "xgboost_corrected": "#26d9ff",
            "lstm_corrected": "#a78bfa",
            "ensemble": "#60a5fa",
            "hour_aware_ensemble": "#42d9ff",
            "seasonal_ensemble": "#34d399",
            "double_ensemble": "#fb923c"
        }

        fig = go.Figure()

        fig.add_scatter(
            x=subset["timestamp"],
            y=subset["actual"],
            name="Actual consumption",
            line=dict(
                color="#edf5ff",
                width=3
            )
        )

        for k in selected:

            fig.add_scatter(
                x=subset["timestamp"],
                y=subset[k],
                name=names[k],
                line=dict(
                    color=palette[k],
                    width=2
                )
            )

        fig.update_layout(
            height=480,
            yaxis_title="Consumption (MWh)",
            hovermode="x unified"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        # Monthly forecasting performance

        st.subheader("Monthly forecasting performance")

        monthly = data.copy()

        monthly["month"] = (
            monthly["timestamp"].dt.strftime("%Y-%m")
        )

        comparison_models = [
            "ensemble",
            "hour_aware_ensemble",
            "seasonal_ensemble"
        ]

        fig = go.Figure()

        for model in comparison_models:

            if model in monthly.columns:

                monthly["error"] = abs(
                    monthly["actual"] - monthly[model]
                )

                monthly_mae = monthly.groupby(
                    "month"
                )["error"].mean()

                fig.add_trace(
                    go.Bar(
                        x=monthly_mae.index,
                        y=monthly_mae.values,
                        name=names[model],
                        marker_color=palette[model]
                    )
                )

        fig.update_layout(
            barmode="group",
            height=400,
            yaxis_title="MAE (MWh)"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        # Forecast reliability

        st.subheader("Historical forecast reliability")

        reliability_model = st.selectbox(
            "Reliability model",
            [
                "hour_aware_ensemble",
                "seasonal_ensemble"
            ],
            format_func=names.get
        )

        valid = data.loc[
            data["actual"] > 0,
            ["actual", reliability_model]
        ].dropna()

        errors = 100 * np.abs(
            valid["actual"] - valid[reliability_model]
        ) / valid["actual"]

        reliability_html = (
            '<div class="reliability-card">'
        )

        for threshold in [2, 5, 10, 15, 20]:

            percentage = float(
                (errors <= threshold).mean() * 100
            )

            reliability_html += f"""
            <div class="reliability-row">
                <span>Within {threshold}% error</span>
                <strong>{percentage:.2f}%</strong>
            </div>

            <div class="reliability-track">

                <div class="reliability-fill"
                     style="width:{percentage}%">
                </div>

            </div>
            """

        reliability_html += "</div>"

        st.markdown(
            reliability_html.replace("\n", ""),
            unsafe_allow_html=True
        )

        # Residual analysis

        st.subheader("Forecast residual distribution")

        residuals = (
            data["actual"] - data[reliability_model]
        )

        fig = go.Figure(

            go.Histogram(
                x=residuals,
                nbinsx=60,
                marker_color="#42d9ff",
                opacity=0.85
            )

        )

        fig.add_vline(
            x=0,
            line_color="white",
            line_dash="dash"
        )

        fig.update_layout(
            height=350,
            xaxis_title="Actual − Predicted (MWh)",
            yaxis_title="Frequency"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

        st.caption(
            "The seasonal adjustments were developed after "
            "inspection of the historical test period. "
            "Independent prospective validation is required."
        )

    except (OSError, KeyError, ValueError) as exc:

        st.error(
            f"Could not load evaluation data: {exc}"
        )


# ============================================================
# AI METHODOLOGY
# ============================================================

with methodology:

    st.header("Hybrid AI forecasting architecture")

    st.write(
        "Danish Demand AI combines gradient boosting, "
        "deep learning and statistical calibration "
        "to forecast electricity demand in Eastern Denmark."
    )

    a, b = st.columns(2)

    with a:

        st.subheader("🌳 XGBoost")

        st.write(
            "A gradient boosting model trained on "
            "meteorological statistics and calendar features."
        )

    with b:

        st.subheader("🧠 LSTM")

        st.write(
            "A recurrent neural network that processes "
            "168-hour sequences of meteorological "
            "and calendar features."
        )

    st.divider()

    st.subheader("1. Multiplicative bias correction")

    st.latex(
        r"\hat{y}_{corrected}=\alpha\hat{y}"
    )

    st.latex(
        r"\alpha^*="
        r"\frac{\sum_i y_i\hat{y}_i}"
        r"{\sum_i\hat{y}_i^2}"
    )

    st.write(
        "Correction coefficients are estimated "
        "using validation predictions."
    )

    st.subheader("2. Weighted ensemble")

    st.latex(
        r"\hat{y}_E=w\hat{y}_{XGB}"
        r"+(1-w)\hat{y}_{LSTM}"
    )

    st.write(
        "The ensemble weight is estimated by minimizing "
        "the mean squared error on the validation dataset."
    )

    st.subheader("3. Hour-aware ensemble")

    st.latex(
        r"\hat{y}_{H}(t)="
        r"\begin{cases}"
        r"(1+\beta)\hat{y}_E(t),"
        r"&12\leq h(t)<18\\"
        r"\hat{y}_E(t),&\text{otherwise}"
        r"\end{cases}"
    )

    st.write(
        "The additional peak-hour correction is "
        "estimated using validation data."
    )

    st.subheader("4. Experimental seasonal correction")

    st.latex(
        r"\hat{y}_{S}(t)="
        r"\begin{cases}"
        r"1.07\hat{y}_E(t),"
        r"&\text{summer},\ 12\leq h(t)<18\\"
        r"0.965\hat{y}_E(t),"
        r"&\text{summer},\ 2\leq h(t)<5\\"
        r"\hat{y}_E(t),&\text{otherwise}"
        r"\end{cases}"
    )

    st.write(
        "The experimental seasonal model applies "
        "additional adjustments during June, July and August."
    )

    st.warning(
        "The seasonal correction factors were selected "
        "after inspecting the test period and require "
        "independent validation."
    )

    st.subheader("Data sources")

    st.markdown("""
    - [Energinet Energy Data Service](https://www.energidataservice.dk/)
    - [Open-Meteo](https://open-meteo.com/)
    - Danish public holidays and calendar information
    """)

    st.subheader("Forecasting limitations")

    st.write(
        "The application predicts consumption for a single "
        "hourly interval 48 hours ahead. Live weather forecast "
        "vintages differ from the historical fixed-lead "
        "training inputs, and historical evaluation metrics "
        "do not guarantee future forecasting accuracy."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Danish Demand AI · Eastern Denmark (DK2) · "
    "Energinet & Open-Meteo · XGBoost + PyTorch LSTM · "
    "Developed by Marinescu Mihnea-Ionut"
)