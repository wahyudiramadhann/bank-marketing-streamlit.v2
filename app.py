import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler, PowerTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.feature_selection import mutual_info_classif
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Bank Marketing Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palet Warna Perbankan dengan Background Putih Bersih
NAVY_DARK = "#0B2545"
PRIMARY_COLOR = "#134074"
SECONDARY_COLOR = "#1D63B8"
ACCENT_GOLD = "#C69214"
MUTED_COLOR = "#94A3B8"

COLOR_SEQUENCE = [
    "#0B2545",  # Deep Navy
    "#1D63B8",  # Corporate Blue
    "#C69214",  # Prestige Gold
    "#0D7A5F",  # Wealth Emerald
    "#4A6FA5",  # Steel Blue
    "#7B8FA1",  # Cool Slate
]

TARGET_COLOR_MAP = {
    "yes": "#134074",
    "no": "#94A3B8",
    "Yes": "#134074",
    "No": "#94A3B8",
    "Berpotensi (Yes)": "#134074",
    "Belum berpotensi (No)": "#94A3B8",
    "Tinggi (>70%)": "#0B2545",
    "Sedang (40%–70%)": "#C69214",
    "Rendah (<40%)": "#94A3B8",
}

BANKING_DIVERGING_SCALE = ["#C69214", "#F8FAFC", "#0B2545"]
BANKING_SEQUENTIAL_SCALE = ["#EEF4FA", "#4A6FA5", "#134074", "#0B2545"]

st.markdown(
    """
    <style>
    /* Paksa latar belakang utama putih bersih */
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background-color: #FFFFFF !important;
        color: #0B2545 !important;
    }
    header[data-testid="stHeader"] {
        background-color: #FFFFFF !important;
    }
    .stDeployButton, #MainMenu {
        visibility: hidden;
    }
    .block-container {
        padding-top: 2.85rem;
        padding-bottom: 0.75rem;
        padding-left: 1.5rem;
        padding-right: 1.5rem;
        max-width: 1400px;
    }

    /* Sidebar putih kebiruan lembut */
    section[data-testid="stSidebar"] {
        background-color: #F4F7FB !important;
        border-right: 1px solid rgba(19, 64, 116, 0.14);
    }
    section[data-testid="stSidebar"] * {
        color: #0B2545;
    }
    section[data-testid="stSidebar"] div[data-testid="stFileUploaderDropzone"] {
        background-color: #FFFFFF;
        padding: 0.5rem 0.6rem;
        border: 1px dashed rgba(19, 64, 116, 0.35);
    }

    /* Kartu Anggota Kelompok di Sidebar */
    .team-card {
        background-color: #FFFFFF;
        border: 1px solid rgba(19, 64, 116, 0.18);
        border-left: 4px solid #C69214;
        border-radius: 8px;
        padding: 0.65rem 0.8rem;
        margin-top: 0.25rem;
        box-shadow: 0 1px 4px rgba(11, 37, 69, 0.04);
    }
    .team-card-title {
        font-size: 0.8rem;
        font-weight: 700;
        color: #134074 !important;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        margin-bottom: 0.4rem;
        padding-bottom: 0.25rem;
        border-bottom: 1px solid rgba(19, 64, 116, 0.12);
    }
    .team-member {
        padding: 0.26rem 0;
        border-bottom: 1px dashed rgba(148, 163, 184, 0.35);
    }
    .team-member:last-child {
        border-bottom: none;
        padding-bottom: 0;
    }
    .member-name {
        display: block;
        font-size: 0.84rem;
        font-weight: 600;
        color: #0B2545 !important;
        line-height: 1.25;
    }
    .member-nim {
        display: block;
        font-size: 0.76rem;
        color: #475569 !important;
        font-family: monospace;
    }

    /* Banner Utama Nuansa Perbankan */
    .hero-box {
        padding: 0.8rem 1.2rem;
        border-radius: 10px;
        background: linear-gradient(135deg, #0B2545 0%, #134074 62%, #1D63B8 100%);
        border-bottom: 3px solid #C69214;
        box-shadow: 0 3px 10px rgba(11, 37, 69, 0.12);
        margin-bottom: 0.5rem;
        color: #FFFFFF !important;
    }
    .hero-title {
        font-size: 1.25rem;
        font-weight: 700;
        margin: 0;
        line-height: 1.25;
        color: #FFFFFF !important;
    }
    .hero-subtitle {
        font-size: 0.82rem;
        color: rgba(255, 255, 255, 0.88) !important;
        margin: 0.2rem 0 0 0;
    }

    /* Kartu konten putih bersih */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-color: rgba(19, 64, 116, 0.16);
        border-radius: 10px;
        box-shadow: 0 1px 4px rgba(11, 37, 69, 0.04);
    }

    /* Header di dalam kartu */
    .card-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0B2545 !important;
        margin: 0 0 0.4rem 0;
        padding-bottom: 0.3rem;
        border-bottom: 1px solid rgba(19, 64, 116, 0.14);
        line-height: 1.3;
    }

    /* Kartu KPI seragam */
    div[data-testid="stMetric"] {
        background-color: #F8FAFD;
        border: 1px solid rgba(19, 64, 116, 0.16);
        border-left: 4px solid #134074;
        border-radius: 8px;
        padding: 0.5rem 0.85rem;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.78rem;
        font-weight: 600;
        color: #475569 !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0B2545 !important;
    }

    /* Tab navigasi portal perbankan */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.25rem;
        border-bottom: 1px solid rgba(19, 64, 116, 0.2);
        margin-bottom: 0.45rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.38rem 0.85rem;
        font-size: 0.85rem;
        font-weight: 600;
        color: #475569;
        border-radius: 6px 6px 0 0;
    }
    .stTabs [aria-selected="true"] {
        background-color: #EEF4FA;
        color: #134074 !important;
        border-bottom: 2px solid #C69214 !important;
    }

    /* Tombol Primary Biru Perbankan */
    button[kind="primary"], div[data-testid="stDownloadButton"] button[kind="primary"] {
        background-color: #134074 !important;
        border-color: #134074 !important;
        color: #FFFFFF !important;
    }
    button[kind="primary"]:hover, div[data-testid="stDownloadButton"] button[kind="primary"]:hover {
        background-color: #0B2545 !important;
        border-color: #C69214 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_fig(fig, height=250, show_legend=True, legend_bottom=False):
    legend_cfg = (
        dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, font=dict(size=11, color=NAVY_DARK))
        if legend_bottom
        else dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1.02, font=dict(size=11, color=NAVY_DARK))
    )
    fig.update_layout(
        title=None,
        height=height,
        margin=dict(l=8, r=8, t=10, b=28 if legend_bottom else 10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(size=11.5, color=NAVY_DARK),
        showlegend=show_legend,
        legend=legend_cfg,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False, tickfont=dict(color=NAVY_DARK))
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False, tickfont=dict(color=NAVY_DARK))
    return fig


def make_donut(df_in, names, values, height=250, color_map=None, max_slices=5):
    work_df = df_in.copy()
    work_df[values] = pd.to_numeric(work_df[values], errors="coerce").fillna(0).clip(lower=0)

    if color_map is None and len(work_df) > max_slices:
        work_df = work_df.sort_values(by=values, ascending=False).reset_index(drop=True)
        top_df = work_df.iloc[:max_slices].copy()
        other_sum = work_df.iloc[max_slices:][values].sum()
        if other_sum > 0:
            other_row = pd.DataFrame({names: ["Lainnya"], values: [other_sum]})
            work_df = pd.concat([top_df, other_row], ignore_index=True)

    kwargs = dict(
        data_frame=work_df,
        names=names,
        values=values,
        hole=0.56,
    )
    if color_map:
        kwargs["color"] = names
        kwargs["color_discrete_map"] = color_map
    else:
        kwargs["color_discrete_sequence"] = COLOR_SEQUENCE

    fig = px.pie(**kwargs)
    fig.update_traces(
        textposition="inside",
        textinfo="percent",
        insidetextorientation="horizontal",
        marker=dict(line=dict(color="#FFFFFF", width=2)),
    )
    fig.update_layout(uniformtext_minsize=10, uniformtext_mode="hide")
    return style_fig(fig, height=height, show_legend=True, legend_bottom=False)


DATA_PATH = Path(__file__).parent / "bank-full.csv"
MODEL_PATH = Path(__file__).parent / "rf_bank_marketing_model.pkl"


@st.cache_data
def load_data(uploaded_file=None):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file, sep=";")
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH, sep=";")


@st.cache_resource
def train_models(data):
    # duration sengaja dipertahankan sesuai eksperimen notebook optimasi.
    work = data.copy()
    if "job" in work and (work["job"] != "unknown").any():
        mode_job = work.loc[work["job"] != "unknown", "job"].mode()
        if not mode_job.empty:
            work["job"] = work["job"].replace("unknown", mode_job.iloc[0])
    # poutcome dihapus karena proporsi unknown sangat tinggi.
    work = work.drop(columns=["poutcome"], errors="ignore")
    X = work.drop(columns=["y"])
    y = work["y"].map({"no": 0, "yes": 1})
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("power", PowerTransformer(method="yeo-johnson")),
        ("scale", RobustScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])
    prep = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=42),
    }
    output, fitted = [], {}
    for name, estimator in estimators.items():
        pipe = ImbPipeline([
            ("preprocessor", prep),
            ("smote", SMOTE(random_state=42)),
            ("model", estimator),
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        output.append({
            "Algoritma": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-Score": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob),
        })
        fitted[name] = pipe
    return pd.DataFrame(output).set_index("Algoritma"), fitted, X_test, y_test, num_cols, cat_cols


# --- SIDEBAR ---
with st.sidebar:
    st.markdown("### 🏦 Bank Marketing")
    st.caption("Portal analitik deposito berjangka & klasifikasi nasabah.")
    uploaded = st.file_uploader("Unggah CSV alternatif", type=["csv"])

df = load_data(uploaded) if uploaded is not None else load_data()

if df is None:
    st.error("Dataset `bank-full.csv` tidak ditemukan. Letakkan file CSV di folder yang sama dengan `app.py`.")
    st.stop()

with st.sidebar:
    st.divider()
    st.markdown("**Status Data & Model**")
    st.caption(f"Sumber: `{uploaded.name if uploaded is not None else 'bank-full.csv'}`")
    st.caption(f"Dimensi: **{len(df):,}** baris × **{len(df.columns)}** kolom")
    if "fitted" in st.session_state:
        st.success("3 Model ML aktif")
    else:
        st.info("Model siap dilatih otomatis")

    st.divider()
    st.markdown(
        """
        <div class="team-card">
            <div class="team-card-title">Anggota Kelompok</div>
            <div class="team-member">
                <span class="member-name">Sestariana</span>
                <span class="member-nim">241011402450</span>
            </div>
            <div class="team-member">
                <span class="member-name">Vina Anjani</span>
                <span class="member-nim">241011400594</span>
            </div>
            <div class="team-member">
                <span class="member-name">Wahyudi Ramadhan</span>
                <span class="member-nim">241011402296</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- HEADER ---
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🏦 Bank Marketing Analytics</p>
        <p class="hero-subtitle">Eksplorasi data nasabah, evaluasi kualitas fitur, segmentasi klaster, dan prediksi massal deposito berjangka.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- TAB UTAMA ---
(
    tab_ringkasan,
    tab_eda,
    tab_kualitas,
    tab_pca,
    tab_model,
    tab_prediksi,
) = st.tabs([
    "Ringkasan",
    "Eksplorasi Data (EDA)",
    "Analisis Kualitas Data",
    "PCA & Clustering",
    "Pemodelan Machine Learning",
    "Prediksi Nasabah",
])

# ==============================================================================
# 1. RINGKASAN
# ==============================================================================
with tab_ringkasan:
    yes_total = int((df["y"] == "yes").sum())
    no_total = int((df["y"] == "no").sum())
    yes_pct = (df["y"] == "yes").mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Nasabah", f"{len(df):,}")
    c2.metric("Jumlah Fitur", f"{len(df.columns) - 1}")
    c3.metric("Berlangganan (Yes)", f"{yes_total:,}")
    c4.metric("Rasio Konversi (Yes)", f"{yes_pct:.2f}%")

    st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)
    left, right = st.columns([1.45, 1], gap="medium")

    with left:
        with st.container(border=True):
            h1, h2 = st.columns([2.5, 1], vertical_alignment="center")
            h1.markdown('<p class="card-title">Preview Dataset Nasabah</p>', unsafe_allow_html=True)
            n_preview = h2.selectbox("Baris", [10, 20, 50], index=1, label_visibility="collapsed")
            st.dataframe(df.head(n_preview), use_container_width=True, height=275)

    with right:
        with st.container(border=True):
            st.markdown('<p class="card-title">Distribusi Target Langganan Deposito</p>', unsafe_allow_html=True)
            target = df["y"].value_counts().rename_axis("Target").reset_index(name="Jumlah")
            fig_target = make_donut(
                target,
                names="Target",
                values="Jumlah",
                height=245,
                color_map=TARGET_COLOR_MAP,
            )
            st.plotly_chart(fig_target, use_container_width=True)
            st.caption(f"Rasio kelas: **{no_total:,}** No vs **{yes_total:,}** Yes (ditangani dengan SMOTE).")

# ==============================================================================
# 2. EKSPLORASI DATA (EDA)
# ==============================================================================
with tab_eda:
    numeric = df.select_dtypes(include=np.number).columns.tolist()
    categorical = [c for c in df.select_dtypes(exclude=np.number).columns.tolist() if c != "y"]

    eda_t1, eda_t2 = st.tabs(["Distribusi Fitur (Numerik & Kategorikal)", "Korelasi & Komposisi Target (Donat)"])

    with eda_t1:
        r1_left, r1_right = st.columns(2, gap="medium")
        with r1_left:
            with st.container(border=True):
                sel_col1, sel_col2 = st.columns([1.6, 1], vertical_alignment="bottom")
                col = sel_col1.selectbox(
                    "Pilih fitur numerik",
                    numeric,
                    index=numeric.index("balance") if "balance" in numeric else 0,
                )
                trim_outlier = sel_col2.checkbox("Potong outlier ekstrem", value=True)
                s_num = df[col].dropna()
                m1, m2, m3 = st.columns(3)
                m1.metric("Rata-rata", f"{s_num.mean():,.1f}")
                m2.metric("Median", f"{s_num.median():,.1f}")
                m3.metric("Std. Deviasi", f"{s_num.std():,.1f}")

                plot_series = s_num
                if trim_outlier and len(s_num) > 0:
                    q_low, q_high = s_num.quantile([0.01, 0.99])
                    plot_series = s_num[(s_num >= q_low) & (s_num <= q_high)]

                fig_num = px.histogram(
                    x=plot_series,
                    nbins=35,
                    marginal="box",
                    color_discrete_sequence=[PRIMARY_COLOR],
                    labels={"x": col, "count": "Jumlah"},
                )
                st.plotly_chart(style_fig(fig_num, height=215, show_legend=False), use_container_width=True)

        with r1_right:
            with st.container(border=True):
                cat = st.selectbox(
                    "Pilih fitur kategorikal",
                    categorical,
                    index=categorical.index("job") if "job" in categorical else 0,
                )
                cat_data = df[cat].value_counts().rename_axis(cat).reset_index(name="Jumlah")
                cm1, cm2 = st.columns(2)
                cm1.metric("Kategori Unik", f"{df[cat].nunique()}")
                cm2.metric("Kategori Terbanyak", f"{cat_data.iloc[0][cat]}")
                fig_cat = make_donut(
                    cat_data,
                    names=cat,
                    values="Jumlah",
                    height=215,
                    max_slices=5,
                )
                st.plotly_chart(fig_cat, use_container_width=True)

    with eda_t2:
        r2_left, r2_right = st.columns(2, gap="medium")
        with r2_left:
            with st.container(border=True):
                st.markdown('<p class="card-title">Matriks Korelasi Fitur Numerik</p>', unsafe_allow_html=True)
                st.caption("Korelasi Pearson antar variabel numerik pada dataset.")
                fig_corr = px.imshow(
                    df[numeric].corr(),
                    text_auto=".2f",
                    aspect="auto",
                    color_continuous_scale=BANKING_DIVERGING_SCALE,
                    zmin=-1,
                    zmax=1,
                )
                st.plotly_chart(style_fig(fig_corr, height=280, show_legend=False), use_container_width=True)

        with r2_right:
            with st.container(border=True):
                h_cat1, h_cat2 = st.columns([1.4, 1], vertical_alignment="center")
                h_cat1.markdown('<p class="card-title">Komposisi Nasabah Berlangganan (Yes)</p>', unsafe_allow_html=True)
                cat_target = h_cat2.selectbox(
                    "Kategori",
                    categorical,
                    index=categorical.index("job") if "job" in categorical else 0,
                    key="eda_cat_target",
                    label_visibility="collapsed",
                )
                st.caption(f"Proporsi nasabah berlangganan berdasarkan fitur **{cat_target}** (Top 5 + Lainnya).")
                yes_by_cat = (
                    df[df["y"] == "yes"][cat_target]
                    .value_counts()
                    .rename_axis(cat_target)
                    .reset_index(name="Jumlah Yes")
                )
                fig_yes_donut = make_donut(
                    yes_by_cat,
                    names=cat_target,
                    values="Jumlah Yes",
                    height=272,
                    max_slices=5,
                )
                st.plotly_chart(fig_yes_donut, use_container_width=True)

# ==============================================================================
# 3. ANALISIS KUALITAS DATA
# ==============================================================================
with tab_kualitas:
    q_t1, q_t2, q_t3, q_t4 = st.tabs([
        "Distribusi & Subpopulasi",
        "Missing Value & Target",
        "Korelasi & Seleksi Fitur",
        "Outlier & Validitas",
    ])

    with q_t1:
        col_a, col_b = st.columns(2, gap="medium")
        with col_a:
            with st.container(border=True):
                st.markdown('<p class="card-title">2. Skewness & Transformasi Yeo-Johnson (Balance)</p>', unsafe_allow_html=True)
                balance = df["balance"].dropna()
                transformed, _ = stats.yeojohnson(balance)
                a, b = st.columns(2)
                a.metric("Skewness Awal", f"{balance.skew():.3f}")
                b.metric("Skewness Yeo-Johnson", f"{pd.Series(transformed).skew():.3f}")
                sample_idx = min(12000, len(balance))
                hist = pd.DataFrame({
                    "Balance Asli": balance.sample(sample_idx, random_state=42).values,
                    "Balance Yeo-Johnson": pd.Series(transformed).sample(sample_idx, random_state=42).values,
                })
                fig_yj = px.histogram(
                    hist,
                    barmode="overlay",
                    opacity=0.68,
                    color_discrete_sequence=[MUTED_COLOR, PRIMARY_COLOR],
                )
                st.plotly_chart(style_fig(fig_yj, height=215, legend_bottom=True), use_container_width=True)

        with col_b:
            with st.container(border=True):
                st.markdown('<p class="card-title">9. Subpopulasi Tersembunyi — Rata-rata Balance per Status Pernikahan</p>', unsafe_allow_html=True)
                if "marital" in df:
                    grouped = df.groupby("marital", as_index=False)["balance"].mean()
                    fig_sub = make_donut(
                        grouped,
                        names="marital",
                        values="balance",
                        height=285,
                        max_slices=5,
                    )
                    st.plotly_chart(fig_sub, use_container_width=True)

    with q_t2:
        m_left, m_right = st.columns(2, gap="medium")
        with m_left:
            with st.container(border=True):
                st.markdown('<p class="card-title">3. Pemeriksaan Missing Value</p>', unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                m1.metric("Baris Asli", f"{len(df):,}")
                m2.metric("Baris Tanpa NaN", f"{len(df.dropna()):,}")
                missing = df.isna().sum().rename("Missing").reset_index().rename(columns={"index": "Fitur"})
                st.dataframe(missing, use_container_width=True, height=215, hide_index=True)

        with m_right:
            with st.container(border=True):
                st.markdown('<p class="card-title">5. Distribusi Kelas Target (Yes vs No)</p>', unsafe_allow_html=True)
                target_q = df["y"].value_counts().rename_axis("Status").reset_index(name="Jumlah")
                fig_tq = make_donut(
                    target_q,
                    names="Status",
                    values="Jumlah",
                    height=285,
                    color_map=TARGET_COLOR_MAP,
                )
                st.plotly_chart(fig_tq, use_container_width=True)

    with q_t3:
        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            with st.container(border=True):
                st.markdown('<p class="card-title">6. Pearson vs Spearman vs Mutual Information</p>', unsafe_allow_html=True)
                features = [c for c in ["age", "balance", "duration", "campaign"] if c in df.columns]
                xx = df[features].fillna(df[features].median())
                yy = (df["y"] == "yes").astype(int)
                pearson = xx.apply(lambda s: abs(stats.pearsonr(s, yy)[0]))
                spearman = xx.apply(lambda s: abs(stats.spearmanr(s, yy)[0]))
                mi = pd.Series(mutual_info_classif(xx, yy, random_state=42), index=features)
                scores = (
                    pd.DataFrame({
                        "Pearson": pearson,
                        "Spearman": spearman,
                        "Mutual Information": mi,
                    })
                    .rename_axis("Fitur")
                    .reset_index()
                    .melt("Fitur", var_name="Metode", value_name="Skor")
                )
                fig_mi = px.bar(
                    scores,
                    x="Fitur",
                    y="Skor",
                    color="Metode",
                    barmode="group",
                    color_discrete_sequence=[NAVY_DARK, SECONDARY_COLOR, ACCENT_GOLD],
                )
                st.plotly_chart(style_fig(fig_mi, height=280, legend_bottom=True), use_container_width=True)

        with c_right:
            with st.container(border=True):
                st.markdown('<p class="card-title">4. Multikolinearitas Fitur Numerik</p>', unsafe_allow_html=True)
                numeric_q = df.select_dtypes(include=np.number)
                fig_mc = px.imshow(
                    numeric_q.corr(),
                    text_auto=".2f",
                    color_continuous_scale=BANKING_DIVERGING_SCALE,
                    zmin=-1,
                    zmax=1,
                )
                st.plotly_chart(style_fig(fig_mc, height=280, show_legend=False), use_container_width=True)

    with q_t4:
        o_left, o_right = st.columns(2, gap="medium")
        with o_left:
            with st.container(border=True):
                st.markdown('<p class="card-title">8. Masking Effect Outlier Balance</p>', unsafe_allow_html=True)
                vals = df["balance"].dropna()
                masked = pd.concat([vals, pd.Series([500000.0])], ignore_index=True)
                z = np.abs(stats.zscore(masked))
                med = np.median(masked)
                mad = np.median(np.abs(masked - med)) or 1.0
                mz = 0.6745 * np.abs(masked - med) / mad
                x1, x2 = st.columns(2)
                x1.metric("Outlier Z-Score (>3)", f"{int((z > 3).sum()):,}")
                x2.metric("Outlier Modified Z (>3.5)", f"{int((mz > 3.5).sum()):,}")
                fig_box = px.box(
                    df,
                    x="balance",
                    points="outliers",
                    color_discrete_sequence=[PRIMARY_COLOR],
                )
                st.plotly_chart(style_fig(fig_box, height=215, show_legend=False), use_container_width=True)

        with o_right:
            with st.container(border=True):
                st.markdown('<p class="card-title">10. Proporsi Outlier Valid Duration (Metode Tukey)</p>', unsafe_allow_html=True)
                if "duration" in df:
                    q1, q3 = df["duration"].quantile([0.25, 0.75])
                    upper = q3 + 1.5 * (q3 - q1)
                    n_out = int((df["duration"] > upper).sum())
                    n_norm = int(len(df) - n_out)
                    dur_donut = pd.DataFrame({
                        "Kategori": [f"Normal ({n_norm:,})", f"Outlier Valid ({n_out:,})"],
                        "Jumlah": [n_norm, n_out],
                    })
                    fig_dur = make_donut(
                        dur_donut,
                        names="Kategori",
                        values="Jumlah",
                        height=205,
                        color_map={
                            f"Normal ({n_norm:,})": PRIMARY_COLOR,
                            f"Outlier Valid ({n_out:,})": ACCENT_GOLD,
                        },
                    )
                    st.plotly_chart(fig_dur, use_container_width=True)
                st.caption(
                    "**1. Data Leakage & 7. ID Semu:** Preprocessing di-fit hanya pada data latih via `Pipeline`, "
                    "dan kolom ID urut dikecualikan."
                )

# ==============================================================================
# 4. PCA & CLUSTERING
# ==============================================================================
with tab_pca:
    numeric_pca = df.select_dtypes(include=np.number).columns.tolist()
    ctrl_col, chart_col = st.columns([1.05, 1.95], gap="medium")

    with ctrl_col:
        with st.container(border=True):
            st.markdown('<p class="card-title">Parameter & Proporsi Cluster</p>', unsafe_allow_html=True)
            sample_n = min(
                int(st.slider("Jumlah sampel", 1000, min(12000, len(df)), min(5000, len(df)), step=500)),
                len(df),
            )
            n_clusters = st.slider("Jumlah cluster (K)", 2, 6, 4)

            sample = df.sample(sample_n, random_state=42)
            Xn = sample[numeric_pca].replace([np.inf, -np.inf], np.nan)
            Xn = Xn.fillna(Xn.median())
            prep = Pipeline([
                ("power", PowerTransformer(method="yeo-johnson")),
                ("scale", RobustScaler()),
            ])
            scaled = prep.fit_transform(Xn)
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(scaled)
            labels = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit_predict(coords)

            st.metric("Varians Dijelaskan (PC1 + PC2)", f"{pca.explained_variance_ratio_.sum() * 100:.2f}%")
            cluster_counts = (
                pd.Series(labels)
                .value_counts()
                .sort_index()
                .rename_axis("Cluster")
                .reset_index(name="Jumlah")
            )
            cluster_counts["Cluster"] = "Cluster " + cluster_counts["Cluster"].astype(str)
            fig_cl_donut = make_donut(
                cluster_counts,
                names="Cluster",
                values="Jumlah",
                height=175,
                max_slices=6,
            )
            st.plotly_chart(fig_cl_donut, use_container_width=True)

    with chart_col:
        with st.container(border=True):
            st.markdown(
                f'<p class="card-title">Proyeksi Klaster K-Means ({n_clusters} Cluster pada {sample_n:,} Sampel)</p>',
                unsafe_allow_html=True,
            )
            plot_df = pd.DataFrame({
                "PC1": coords[:, 0],
                "PC2": coords[:, 1],
                "Cluster": ["Cluster " + str(lbl) for lbl in labels],
            }).sort_values("Cluster")
            fig_pca = px.scatter(
                plot_df,
                x="PC1",
                y="PC2",
                color="Cluster",
                opacity=0.72,
                color_discrete_sequence=COLOR_SEQUENCE,
            )
            fig_pca.update_traces(marker=dict(size=6))
            st.plotly_chart(style_fig(fig_pca, height=365), use_container_width=True)

# ==============================================================================
# 5. PEMODELAN MACHINE LEARNING
# ==============================================================================
with tab_model:
    bar_l, bar_r = st.columns([2.7, 1], vertical_alignment="center")
    bar_l.caption(
        "Alur Pipeline: Train-Test Split (80:20 Stratified) → Imputasi → Yeo-Johnson → "
        "RobustScaler / One-Hot Encoding → SMOTE → Classifier."
    )
    if bar_r.button("Latih / Perbarui Model", type="primary", use_container_width=True):
        with st.spinner("Melatih Logistic Regression, Decision Tree, dan Random Forest..."):
            comparison, fitted, X_test, y_test, num_cols, cat_cols = train_models(df)
            st.session_state["comparison"] = comparison
            st.session_state["fitted"] = fitted
            st.session_state["X_test"] = X_test
            st.session_state["y_test"] = y_test

    if "comparison" not in st.session_state:
        with st.spinner("Menyiapkan model baseline (Logistic Regression, Decision Tree, Random Forest)..."):
            comparison, fitted, X_test, y_test, num_cols, cat_cols = train_models(df)
            st.session_state["comparison"] = comparison
            st.session_state["fitted"] = fitted
            st.session_state["X_test"] = X_test
            st.session_state["y_test"] = y_test

    comp = st.session_state["comparison"]
    m_t1, m_t2 = st.tabs(["Perbandingan Tiga Algoritma", "Evaluasi Detail (Confusion Matrix, Donat & ROC)"])

    with m_t1:
        top_l, top_r = st.columns([1.05, 1.25], gap="medium")
        with top_l:
            with st.container(border=True):
                st.markdown('<p class="card-title">Tabel Metrik Evaluasi</p>', unsafe_allow_html=True)
                st.dataframe(
                    comp.style.format("{:.4f}").highlight_max(axis=0, color="#DCE7F5"),
                    use_container_width=True,
                )
                st.caption("Nilai tertinggi pada setiap metrik ditandai biru korporat.")

        with top_r:
            with st.container(border=True):
                st.markdown('<p class="card-title">Perbandingan Performa pada Data Uji</p>', unsafe_allow_html=True)
                comp_melt = comp.reset_index().melt("Algoritma", var_name="Metrik", value_name="Skor")
                fig_comp = px.bar(
                    comp_melt,
                    x="Algoritma",
                    y="Skor",
                    color="Metrik",
                    barmode="group",
                    color_discrete_sequence=COLOR_SEQUENCE,
                )
                fig_comp.update_yaxes(range=[0, 1.05])
                st.plotly_chart(style_fig(fig_comp, height=255, legend_bottom=True), use_container_width=True)

    with m_t2:
        sel_c1, sel_c2 = st.columns([1.5, 1], vertical_alignment="bottom")
        chosen = sel_c1.selectbox(
            "Pilih model untuk dievaluasi",
            list(st.session_state["fitted"].keys()),
            index=2,
        )
        if sel_c2.button("Simpan & Siapkan Unduhan Random Forest (.pkl)", use_container_width=True):
            joblib.dump(st.session_state["fitted"]["Random Forest"], MODEL_PATH)
            with open(MODEL_PATH, "rb") as f:
                st.download_button(
                    "Klik untuk Unduh rf_bank_marketing_model.pkl",
                    f,
                    file_name=MODEL_PATH.name,
                    mime="application/octet-stream",
                    use_container_width=True,
                )

        pipe = st.session_state["fitted"][chosen]
        yt = st.session_state["y_test"]
        pred = pipe.predict(st.session_state["X_test"])
        prob = pipe.predict_proba(st.session_state["X_test"])[:, 1]
        cm = confusion_matrix(yt, pred)

        ev1, ev2, ev3 = st.columns([1, 1.15, 1.05], gap="small")
        with ev1:
            with st.container(border=True):
                st.markdown(f'<p class="card-title">Confusion Matrix — {chosen}</p>', unsafe_allow_html=True)
                fig_cm = px.imshow(
                    cm,
                    text_auto=True,
                    x=["Prediksi No", "Prediksi Yes"],
                    y=["Aktual No", "Aktual Yes"],
                    color_continuous_scale=BANKING_SEQUENTIAL_SCALE,
                )
                st.plotly_chart(style_fig(fig_cm, height=240, show_legend=False), use_container_width=True)

        with ev2:
            with st.container(border=True):
                st.markdown('<p class="card-title">Proporsi Hasil Klasifikasi (Donat)</p>', unsafe_allow_html=True)
                tn, fp, fn, tp = cm.ravel()
                cm_donut = pd.DataFrame({
                    "Kategori": ["True Negative (TN)", "True Positive (TP)", "False Positive (FP)", "False Negative (FN)"],
                    "Jumlah": [int(tn), int(tp), int(fp), int(fn)],
                })
                fig_cm_donut = make_donut(
                    cm_donut,
                    names="Kategori",
                    values="Jumlah",
                    height=240,
                    color_map={
                        "True Negative (TN)": "#0B2545",
                        "True Positive (TP)": "#1D63B8",
                        "False Positive (FP)": "#C69214",
                        "False Negative (FN)": "#94A3B8",
                    },
                )
                st.plotly_chart(fig_cm_donut, use_container_width=True)

        with ev3:
            with st.container(border=True):
                auc_val = roc_auc_score(yt, prob)
                st.markdown(f'<p class="card-title">ROC Curve (AUC = {auc_val:.4f})</p>', unsafe_allow_html=True)
                fpr, tpr, _ = roc_curve(yt, prob)
                fig_roc = go.Figure()
                fig_roc.add_trace(
                    go.Scatter(
                        x=fpr,
                        y=tpr,
                        mode="lines",
                        line=dict(color=PRIMARY_COLOR, width=3),
                    )
                )
                fig_roc.add_shape(
                    type="line",
                    x0=0,
                    y0=0,
                    x1=1,
                    y1=1,
                    line=dict(dash="dash", color=ACCENT_GOLD),
                )
                fig_roc.update_layout(
                    xaxis_title="False Positive Rate",
                    yaxis_title="True Positive Rate",
                )
                st.plotly_chart(style_fig(fig_roc, height=240, show_legend=False), use_container_width=True)

# ==============================================================================
# 6. PREDIKSI NASABAH (SEKALIGUS SEMUA)
# ==============================================================================
with tab_prediksi:
    if "fitted" not in st.session_state:
        comparison, fitted, X_test, y_test, num_cols, cat_cols = train_models(df)
        st.session_state["comparison"] = comparison
        st.session_state["fitted"] = fitted
        st.session_state["X_test"] = X_test
        st.session_state["y_test"] = y_test

    ctl1, ctl2, ctl3, ctl4 = st.columns([1.15, 1.15, 1.4, 1.1], vertical_alignment="bottom")
    model_name = ctl1.selectbox(
        "Algoritma Prediksi Massal",
        list(st.session_state["fitted"].keys()),
        index=2,
        key="batch_model_name",
    )
    data_source = ctl2.selectbox(
        "Sumber Data Nasabah",
        ["Seluruh Dataset Utama", "Unggah File CSV Baru"],
        key="batch_source_mode",
    )

    prediction_data = None
    source_tag = f"main_{len(df)}"
    if data_source == "Unggah File CSV Baru":
        prediction_file = ctl3.file_uploader(
            "Unggah CSV",
            type=["csv"],
            key="prediction_csv",
            label_visibility="collapsed",
        )
        if prediction_file is not None:
            try:
                prediction_data = pd.read_csv(prediction_file, sep=None, engine="python")
                source_tag = f"upload_{prediction_file.name}_{len(prediction_data)}"
            except Exception as exc:
                st.error(f"File CSV tidak dapat dibaca: {exc}")
        else:
            ctl3.caption("Pilih file CSV nasabah untuk diprediksi sekaligus.")
    else:
        prediction_data = df.drop(columns=["y"], errors="ignore").copy()
        ctl3.caption(f"Mode otomatis: **{len(prediction_data):,}** nasabah diprediksi sekaligus.")

    if prediction_data is not None:
        prediction_input = prediction_data.drop(columns=["y", "poutcome"], errors="ignore").copy()
        expected_columns = list(st.session_state["X_test"].columns)
        missing_columns = [c for c in expected_columns if c not in prediction_input.columns]

        if missing_columns:
            st.error("Kolom wajib belum tersedia pada CSV: " + ", ".join(missing_columns))
        else:
            cache_key = f"{model_name}::{source_tag}"
            if st.session_state.get("batch_cache_key") != cache_key:
                prediction_input = prediction_input[expected_columns]
                pipe = st.session_state["fitted"][model_name]
                predictions = pipe.predict(prediction_input)
                probabilities = pipe.predict_proba(prediction_input)[:, 1]

                result = prediction_data.copy().reset_index(drop=True)
                result["Prediksi"] = np.where(predictions == 1, "Yes", "No")
                result["Probabilitas Yes (%)"] = (probabilities * 100).round(2)
                st.session_state["batch_cache_key"] = cache_key
                st.session_state["batch_result_df"] = result
            else:
                result = st.session_state["batch_result_df"]

            csv_bytes = result.to_csv(index=False).encode("utf-8-sig")
            ctl4.download_button(
                "Unduh Semua Hasil (CSV)",
                data=csv_bytes,
                file_name="hasil_prediksi_seluruh_nasabah.csv",
                mime="text/csv",
                type="primary",
                use_container_width=True,
            )

            yes_count = int((result["Prediksi"] == "Yes").sum())
            no_count = int((result["Prediksi"] == "No").sum())
            total = len(result)

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Diprediksi Sekaligus", f"{total:,} nasabah")
            m2.metric("Berpotensi Berlangganan (Yes)", f"{yes_count:,} ({yes_count / total * 100:.1f}%)")
            m3.metric("Belum Berpotensi (No)", f"{no_count:,} ({no_count / total * 100:.1f}%)")

            p_t1, p_t2 = st.tabs(["Ringkasan Grafik Donat", "Tabel Seluruh Hasil Prediksi"])

            with p_t1:
                chart_l, chart_r = st.columns(2, gap="medium")
                donut_data = pd.DataFrame({
                    "Hasil": ["Berpotensi (Yes)", "Belum berpotensi (No)"],
                    "Jumlah": [yes_count, no_count],
                })
                with chart_l:
                    with st.container(border=True):
                        st.markdown(f'<p class="card-title">Komposisi Hasil Prediksi ({model_name})</p>', unsafe_allow_html=True)
                        fig_don = make_donut(
                            donut_data,
                            names="Hasil",
                            values="Jumlah",
                            height=240,
                            color_map=TARGET_COLOR_MAP,
                        )
                        st.plotly_chart(fig_don, use_container_width=True)

                with chart_r:
                    with st.container(border=True):
                        st.markdown('<p class="card-title">Segmentasi Probabilitas Berlangganan</p>', unsafe_allow_html=True)
                        segmen = pd.cut(
                            result["Probabilitas Yes (%)"],
                            bins=[-0.1, 40, 70, 100.1],
                            labels=["Rendah (<40%)", "Sedang (40%–70%)", "Tinggi (>70%)"],
                        )
                        seg_df = (
                            segmen.value_counts()
                            .rename_axis("Tingkat Potensi")
                            .reset_index(name="Jumlah")
                        )
                        fig_seg = make_donut(
                            seg_df,
                            names="Tingkat Potensi",
                            values="Jumlah",
                            height=240,
                            color_map=TARGET_COLOR_MAP,
                        )
                        st.plotly_chart(fig_seg, use_container_width=True)

            with p_t2:
                with st.container(border=True):
                    f_col, info_col = st.columns([1, 2.5], vertical_alignment="center")
                    filter_status = f_col.selectbox(
                        "Filter status prediksi",
                        ["Semua", "Yes", "No"],
                        key="prediction_filter",
                    )
                    shown = result if filter_status == "Semua" else result[result["Prediksi"] == filter_status]
                    info_col.caption(
                        f"Menampilkan **{len(shown):,}** dari **{total:,}** nasabah hasil prediksi massal menggunakan **{model_name}**."
                    )
                    st.dataframe(shown, use_container_width=True, height=235)