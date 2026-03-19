# app.py
import io
import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(page_title="3D Numeric Explorer", layout="wide")


# -----------------------------
# Helpers
# -----------------------------
BINARY_OPS = ["None", "Add", "Subtract", "Multiply", "Divide"]
TRANSFORMS = ["None", "Log", "Log10", "Sqrt", "Square", "Standardize", "Min-Max Scale", "Abs"]


@dataclass
class AxisConfig:
    base_col: str
    binary_op: str
    second_col: Optional[str]
    transform: str
    custom_name: str


def safe_numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def apply_binary_op(
    s1: pd.Series,
    op: str,
    s2: Optional[pd.Series] = None,
) -> pd.Series:
    if op == "None" or s2 is None:
        return s1.copy()

    if op == "Add":
        return s1 + s2
    if op == "Subtract":
        return s1 - s2
    if op == "Multiply":
        return s1 * s2
    if op == "Divide":
        s2 = s2.replace(0, np.nan)
        return s1 / s2

    return s1.copy()


def apply_transform(s: pd.Series, transform: str) -> pd.Series:
    s = s.astype(float)

    if transform == "None":
        return s
    if transform == "Log":
        return np.log(s.where(s > 0))
    if transform == "Log10":
        return np.log10(s.where(s > 0))
    if transform == "Sqrt":
        return np.sqrt(s.where(s >= 0))
    if transform == "Square":
        return s ** 2
    if transform == "Standardize":
        std = s.std()
        return (s - s.mean()) / std if pd.notna(std) and std != 0 else pd.Series(np.nan, index=s.index)
    if transform == "Min-Max Scale":
        s_min, s_max = s.min(), s.max()
        if pd.isna(s_min) or pd.isna(s_max) or s_max == s_min:
            return pd.Series(np.nan, index=s.index)
        return (s - s_min) / (s_max - s_min)
    if transform == "Abs":
        return s.abs()

    return s


def build_label(base_col: str, binary_op: str, second_col: Optional[str], transform: str, custom_name: str) -> str:
    if custom_name.strip():
        return custom_name.strip()

    expr = base_col
    if binary_op != "None" and second_col:
        symbol_map = {
            "Add": "+",
            "Subtract": "-",
            "Multiply": "*",
            "Divide": "/",
        }
        expr = f"({base_col} {symbol_map[binary_op]} {second_col})"

    if transform != "None":
        expr = f"{transform}({expr})"

    return expr


def compute_axis(df: pd.DataFrame, cfg: AxisConfig) -> Tuple[pd.Series, str]:
    s1 = safe_numeric_series(df, cfg.base_col)
    s2 = safe_numeric_series(df, cfg.second_col) if cfg.second_col else None
    combined = apply_binary_op(s1, cfg.binary_op, s2)
    transformed = apply_transform(combined, cfg.transform)
    label = build_label(cfg.base_col, cfg.binary_op, cfg.second_col, cfg.transform, cfg.custom_name)
    return transformed, label


def load_data(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return pd.DataFrame()

    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".txt"):
        return pd.read_csv(uploaded_file, sep=None, engine="python")
    if name.endswith(".csv.gz"):
        return pd.read_csv(uploaded_file, compression='gzip')
    raise ValueError("Please upload a CSV, CSV.GZ or TXT file.")


def default_demo_data() -> pd.DataFrame:
    np.random.seed(42)
    n = 300
    x1 = np.random.normal(50, 10, n)
    x2 = np.random.normal(100, 25, n)
    x3 = x1 * 0.7 + np.random.normal(0, 5, n)
    x4 = np.random.lognormal(mean=2.8, sigma=0.4, size=n)
    cat = np.random.choice(["A", "B", "C"], size=n)

    return pd.DataFrame(
        {
            "feature_1": x1,
            "feature_2": x2,
            "feature_3": x3,
            "feature_4": x4,
            "group": cat,
        }
    )


# -----------------------------
# Sidebar / input
# -----------------------------
st.title("3D Scatter Plot Explorer")
st.caption("Upload a CSV, choose numeric variables for X/Y/Z, optionally build interaction terms, and apply transformations.")

with st.sidebar:
    st.header("Data")
    uploaded_file = st.file_uploader("Upload CSV", type=["csv", "txt", 'csv.gz'])
    use_demo = st.checkbox("Use demo data", value=uploaded_file is None)

    st.markdown("---")
    st.header("Plot options")
    point_size = st.slider("Point size", 3, 14, 6)
    opacity = st.slider("Opacity", 0.1, 1.0, 0.75, 0.05)
    max_rows = st.number_input("Max rows to plot", min_value=100, max_value=200000, value=15000, step=100)


# -----------------------------
# Data loading
# -----------------------------
try:
    if use_demo:
        df = default_demo_data()
        st.info("Using demo dataset.")
    else:
        df = load_data(uploaded_file)
    if ('price' in df.columns.tolist()) and (isinstance(df['price'].iloc[0], str)):
        df['price'] = df['price'].fillna('0').apply(lambda x: float(x.replace('$', '').replace(',', '')))

except Exception as e:
    st.error(f"Could not read file: {e}")
    st.stop()

if df.empty:
    st.warning("Upload a CSV or enable demo data to continue.")
    st.stop()

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

if len(numeric_cols) < 3:
    st.error("Your dataset needs at least 3 numeric columns.")
    st.write("Detected columns:", list(df.columns))
    st.stop()

non_numeric_cols = [c for c in df.columns if c not in numeric_cols]


# -----------------------------
# Axis configuration UI
# -----------------------------
def axis_editor(title: str, default_col: str, key_prefix: str) -> AxisConfig:
    with st.container(border=True):
        st.subheader(title)

        col1, col2 = st.columns(2)
        with col1:
            base_col = st.selectbox(
                f"{title} base variable",
                options=numeric_cols,
                index=numeric_cols.index(default_col) if default_col in numeric_cols else 0,
                key=f"{key_prefix}_base",
            )
        with col2:
            transform = st.selectbox(
                f"{title} transform",
                options=TRANSFORMS,
                index=0,
                key=f"{key_prefix}_transform",
            )

        binary_op = st.selectbox(
            f"{title} interaction / combine with another variable",
            options=BINARY_OPS,
            index=0,
            key=f"{key_prefix}_op",
        )

        second_col = None
        if binary_op != "None":
            second_col = st.selectbox(
                f"{title} second variable",
                options=numeric_cols,
                index=min(1, len(numeric_cols) - 1),
                key=f"{key_prefix}_second",
            )

        custom_name = st.text_input(
            f"{title} custom label (optional)",
            value="",
            key=f"{key_prefix}_label",
        )

        return AxisConfig(
            base_col=base_col,
            binary_op=binary_op,
            second_col=second_col,
            transform=transform,
            custom_name=custom_name,
        )

tabs = st.tabs(['Dashboard', 'Data'])
with tabs[0]:
    st.markdown("## Configure axes")

    x_default = numeric_cols[0]
    y_default = numeric_cols[1]
    z_default = numeric_cols[2]

    col_x, col_y, col_z = st.columns(3)
    with col_x:
        x_cfg = axis_editor("X Axis", x_default, "x")
    with col_y:
        y_cfg = axis_editor("Y Axis", y_default, "y")
    with col_z:
        z_cfg = axis_editor("Z Axis", z_default, "z")


    # -----------------------------
    # Optional coloring and filtering
    # -----------------------------
    st.markdown("## Display settings")
    col_a, col_b = st.columns(2)

    with col_a:
        color_col = st.selectbox(
            "Color by",
            options=["None"] + non_numeric_cols + numeric_cols,
            index=0,
        )

    with col_b:
        hover_cols = st.multiselect(
            "Extra hover columns",
            options=list(df.columns),
            default=[],
        )


    # -----------------------------
    # Compute derived axes
    # -----------------------------
    x_vals, x_label = compute_axis(df, x_cfg)
    y_vals, y_label = compute_axis(df, y_cfg)
    z_vals, z_label = compute_axis(df, z_cfg)

    plot_df = df.copy()
    plot_df[x_label] = x_vals
    plot_df[y_label] = y_vals
    plot_df[z_label] = z_vals

    required_cols = [x_label, y_label, z_label]
    plot_df = plot_df.dropna(subset=required_cols).copy()

    if plot_df.empty:
        st.error("No rows remain after applying transformations. Try different variables or transformations.")
        st.stop()

    if len(plot_df) > max_rows:
        plot_df = plot_df.sample(max_rows, random_state=42)

    # Cast numeric color column safely if needed
    if color_col != "None" and color_col in numeric_cols:
        plot_df[color_col] = pd.to_numeric(plot_df[color_col], errors="coerce")


    # -----------------------------
    # Plot
    # -----------------------------
    st.markdown("## 3D Scatter Plot")

    fig_kwargs = dict(
        data_frame=plot_df,
        x=x_label,
        y=y_label,
        z=z_label,
        hover_data=hover_cols if hover_cols else None,
    )

    if color_col != "None":
        fig_kwargs["color"] = color_col

    fig = px.scatter_3d(**fig_kwargs)

    fig.update_traces(marker=dict(size=point_size, opacity=opacity))
    fig.update_layout(
        height=700,
        margin=dict(l=10, r=10, t=40, b=10),
        scene=dict(
            xaxis_title=x_label,
            yaxis_title=y_label,
            zaxis_title=z_label,
        ),
    )

    st.plotly_chart(fig, use_container_width=True)


    # -----------------------------
    # Summary / preview
    # -----------------------------
    st.markdown("## Data preview")
    st.write(f"Rows plotted: **{len(plot_df):,}**")

    with st.expander("Preview derived columns"):
        preview_cols = [x_label, y_label, z_label]
        if color_col != "None":
            preview_cols.append(color_col)
        preview_cols.extend([c for c in hover_cols if c not in preview_cols])
        st.dataframe(plot_df[preview_cols].head(20), use_container_width=True)

    with st.expander("Summary statistics for plotted axes"):
        st.dataframe(plot_df[[x_label, y_label, z_label]].describe().T, use_container_width=True)


    # -----------------------------
    # Footer instructions
    # -----------------------------
    st.markdown(
    """
    ### How to run
    Save as `app.py`, then run:
    
    ```bash
    streamlit run app.py
    """
    )

with tabs[1]:
    page_size = 10000
    page = st.number_input("Page", min_value=1, value=1)

    start = (page - 1) * page_size
    end = start + page_size

    st.dataframe(df.iloc[start:end])
