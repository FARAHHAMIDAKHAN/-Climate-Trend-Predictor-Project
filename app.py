import os
import io
import pandas as pd
import streamlit as st
import plotly.graph_objects as go


PREDICTIONS_CSV = os.path.join(os.path.dirname(__file__), "future_predictions_combined.csv")


def load_predictions(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        # Try to generate predictions by running the pipeline
        try:
            from pipeline import main as pipeline_main  # type: ignore
            with st.spinner("Generating predictions via pipeline.py ..."):
                pipeline_main()
        except Exception as e:
            st.error(f"Predictions file not found and pipeline failed: {e}")
            st.stop()
    df = pd.read_csv(path)
    required = {"Year", "CO2_ppm_pred", "Temp_Anomaly_C_pred", "SeaLevel_mm_pred"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"Missing columns in predictions CSV: {sorted(missing)}")
        st.stop()
    return df


def build_chart(
    df: pd.DataFrame,
    metric_key: str,
    title: str,
    y_label: str,
    color: str,
    *,
    show_markers: bool,
    show_rangeslider: bool,
    template: str,
) -> go.Figure:
    def hex_to_rgba(hex_color: str, alpha: float) -> str:
        hex_color = hex_color.lstrip('#')
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return f"rgba({r},{g},{b},{alpha})"

    fig = go.Figure()
    # Main line with optional markers
    fig.add_trace(
        go.Scatter(
            x=df["Year"],
            y=df[metric_key],
            name=title,
            mode="lines+markers" if show_markers else "lines",
            line=dict(color=color, width=3),
            marker=dict(size=6, color=color, line=dict(width=0)),
            hovertemplate="Year=%{x}<br>Value=%{y:.3f}<extra></extra>",
        )
    )
    # Soft area fill for a more colorful look
    fig.add_trace(
        go.Scatter(
            x=df["Year"],
            y=df[metric_key],
            mode="lines",
            line=dict(color=hex_to_rgba(color, 0.0)),
            fill="tozeroy",
            fillcolor=hex_to_rgba(color, 0.18),
            name="",
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Year",
        yaxis_title=y_label,
        template=template,
        paper_bgcolor="rgba(250,250,252,1)" if template == "plotly_white" else "rgba(17,17,17,1)",
        plot_bgcolor="rgba(255,255,255,1)" if template == "plotly_white" else "rgba(24,24,24,1)",
        colorway=[color],
        font=dict(color="#222222" if template == "plotly_white" else "#eaeaea", size=14),
        title_font=dict(size=22, color="#111111" if template == "plotly_white" else "#ffffff"),
        hovermode="x unified",
        margin=dict(l=40, r=20, t=60, b=40),
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(180,180,180,0.35)" if template == "plotly_white" else "rgba(70,70,70,0.35)",
            tickfont=dict(size=13, color="#333333" if template == "plotly_white" else "#dddddd"),
            rangeslider=dict(visible=show_rangeslider),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(180,180,180,0.35)" if template == "plotly_white" else "rgba(70,70,70,0.35)",
            tickfont=dict(size=13, color="#333333" if template == "plotly_white" else "#dddddd"),
        ),
        legend=dict(font=dict(size=13), bgcolor='rgba(255,255,255,0.7)' if template == "plotly_white" else 'rgba(32,32,32,0.6)')
    )
    # Quick range buttons
    fig.update_xaxes(
        rangeselector=dict(
            buttons=list(
                [
                    dict(count=5, label="5y", step="year", stepmode="backward"),
                    dict(count=10, label="10y", step="year", stepmode="backward"),
                    dict(step="all", label="All"),
                ]
            )
        )
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="Climate Dashboard", layout="wide")
    st.title("Climate Metrics (Predictions)")
    st.caption("Interactive view of predictions from future_predictions_combined.csv")

    pred = load_predictions(PREDICTIONS_CSV)

    # Sidebar controls
    st.sidebar.header("Controls")
    metric_label_to_key = {
        "CO2 (ppm)": ("CO2_ppm_pred", "CO2 Levels: Prediction", "CO2 (ppm)", "#d62728"),
        "Temperature Anomaly (°C)": ("Temp Anomaly: Prediction", "Temperature Anomaly (°C)", "#ff7f0e"),
        "Sea Level (mm)": ("Sea Level: Prediction", "Sea Level (mm)", "#9467bd"),
    }
    # Map labels to keys for new dict
    metric_options = list(metric_label_to_key.keys())
    metric_label = st.sidebar.selectbox("Metric", metric_options, index=0)
    if metric_label == "CO2 (ppm)":
        key = "CO2_ppm_pred"; title = "CO2 Levels: Prediction"; y_label = "CO2 (ppm)"; color = "#d62728"
    elif metric_label == "Temperature Anomaly (°C)":
        key = "Temp_Anomaly_C_pred"; title = "Global Temperature Anomaly: Prediction"; y_label = "Temperature Anomaly (°C)"; color = "#ff7f0e"
    else:
        key = "SeaLevel_mm_pred"; title = "Global Mean Sea Level: Prediction"; y_label = "Sea Level (mm)"; color = "#9467bd"

    theme_choice = st.sidebar.radio("Theme", ["Light", "Dark"], horizontal=True)
    template = "plotly_white" if theme_choice == "Light" else "plotly_dark"
    show_markers = st.sidebar.toggle("Show markers", value=True)
    show_rangeslider = st.sidebar.toggle("Range slider", value=True)
    show_table = st.sidebar.toggle("Show data table", value=False)

    # Summary cards
    c1, c2, c3 = st.columns(3)
    first_val = float(pred[key].iloc[0])
    last_val = float(pred[key].iloc[-1])
    delta = last_val - first_val
    pct = (delta / first_val * 100.0) if first_val != 0 else 0.0
    c1.metric(label="Start", value=f"{first_val:.3f}")
    c2.metric(label="End", value=f"{last_val:.3f}", delta=f"{delta:+.3f}")
    c3.metric(label="Change (%)", value=f"{pct:+.2f}%")

    # Chart
    fig = build_chart(
        pred, key, title, y_label, color,
        show_markers=show_markers,
        show_rangeslider=show_rangeslider,
        template=template,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Table and download
    if show_table:
        st.subheader("Data")
        st.dataframe(pred[["Year", key]].rename(columns={key: metric_label}), use_container_width=True)

    csv_buf = io.StringIO()
    pred[["Year", key]].to_csv(csv_buf, index=False)
    st.download_button(
        label="Download current metric (CSV)",
        data=csv_buf.getvalue(),
        file_name=f"{key}.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()


