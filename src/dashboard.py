# dashboard.py - PHIÊN BẢN NÂNG CẤP
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from customer_segmentation_pipeline import run_pipeline

# ─────────────────────────────────────────────
# CẤU HÌNH TRANG & STYLE
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Segmentation · Analytics",
    page_icon="🧩",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    /* Nền tổng thể */
    .stApp {
        background: #0d0f14;
        color: #e8eaf0;
    }

    /* Ẩn header mặc định */
    #MainMenu, footer, header { visibility: hidden; }

    /* Tiêu đề lớn */
    .hero-title {
        font-family: 'Syne', sans-serif;
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, #7c6af7 0%, #a78bfa 40%, #38bdf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.2rem;
        letter-spacing: -0.5px;
    }

    .hero-sub {
        font-family: 'DM Sans', sans-serif;
        font-size: 0.95rem;
        color: #7c8194;
        font-weight: 300;
        letter-spacing: 0.5px;
    }

    /* Metric cards */
    .metric-card {
        background: #16181f;
        border: 1px solid #252836;
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        position: relative;
        overflow: hidden;
    }
    .metric-card::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, #7c6af7, #38bdf8);
    }
    .metric-label {
        font-size: 0.75rem;
        color: #5c6070;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 500;
    }
    .metric-value {
        font-family: 'Syne', sans-serif;
        font-size: 2rem;
        font-weight: 700;
        color: #e8eaf0;
        line-height: 1.1;
        margin-top: 0.3rem;
    }
    .metric-delta {
        font-size: 0.78rem;
        color: #34d399;
        margin-top: 0.2rem;
    }

    /* Section header */
    .section-header {
        font-family: 'Syne', sans-serif;
        font-size: 1.1rem;
        font-weight: 700;
        color: #c8cadb;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin: 2rem 0 1rem 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .section-header::after {
        content: '';
        flex: 1;
        height: 1px;
        background: linear-gradient(90deg, #252836, transparent);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background: #16181f;
        border-radius: 10px;
        padding: 4px;
        gap: 2px;
        border: 1px solid #252836;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        color: #7c8194;
        border-radius: 8px;
        font-family: 'DM Sans', sans-serif;
        font-size: 0.85rem;
        padding: 0.5rem 1.2rem;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background: #252836 !important;
        color: #a78bfa !important;
        font-weight: 600;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #0a0c10;
        border-right: 1px solid #1a1d26;
    }
    [data-testid="stSidebar"] .stMarkdown {
        color: #9ca3af;
    }

    /* Insight card */
    .insight-card {
        background: #16181f;
        border: 1px solid #252836;
        border-left: 3px solid #7c6af7;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .insight-title {
        font-family: 'Syne', sans-serif;
        font-size: 0.88rem;
        font-weight: 700;
        color: #a78bfa;
        margin-bottom: 0.3rem;
    }
    .insight-text {
        font-size: 0.83rem;
        color: #9ca3af;
        line-height: 1.6;
    }

    /* Marketing tag */
    .tag {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-right: 4px;
    }
    .tag-vip    { background: #312e81; color: #a5b4fc; }
    .tag-loyal  { background: #134e4a; color: #6ee7b7; }
    .tag-risk   { background: #450a0a; color: #fca5a5; }
    .tag-new    { background: #1e3a5f; color: #93c5fd; }

    /* Dataframe */
    [data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

    /* Divider */
    hr { border-color: #1e2130; }

    /* Buttons */
    .stButton button {
        background: linear-gradient(135deg, #7c6af7, #5b4fcf);
        color: white;
        border: none;
        border-radius: 8px;
        font-family: 'Syne', sans-serif;
        font-weight: 600;
        letter-spacing: 0.5px;
        padding: 0.5rem 1.5rem;
        transition: opacity 0.2s;
    }
    .stButton button:hover { opacity: 0.85; }

    /* Selectbox / Slider */
    .stSelectbox label, .stSlider label, .stTextInput label {
        color: #7c8194 !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        text-transform: uppercase;
        letter-spacing: 0.8px;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# PLOTLY DARK THEME (dùng chung)
# ─────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='DM Sans', color='#9ca3af', size=12),
    title_font=dict(family='Syne', color='#c8cadb', size=15),
    legend=dict(
        bgcolor='rgba(22,24,31,0.8)',
        bordercolor='#252836',
        borderwidth=1,
        font=dict(size=11)
    ),
    xaxis=dict(gridcolor='#1e2130', linecolor='#252836', tickfont=dict(size=11)),
    yaxis=dict(gridcolor='#1e2130', linecolor='#252836', tickfont=dict(size=11)),
    margin=dict(l=20, r=20, t=50, b=20)
)

COLOR_SEQ = ['#7c6af7', '#38bdf8', '#34d399', '#f472b6', '#fb923c', '#a3e635']

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 1rem 0 0.5rem'>
        <div style='font-family: Syne, sans-serif; font-size: 1.1rem; font-weight: 800;
                    color: #a78bfa; letter-spacing: 1px;'>🧩 SEGMENTATION</div>
        <div style='font-size: 0.72rem; color: #5c6070; letter-spacing: 1.5px; 
                    text-transform: uppercase; margin-top: 2px;'>Customer Analytics</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # Tìm file mặc định
    default_paths = ["../data/archive/data.csv", "../data/data.csv",
                     "data/archive/data.csv", "data/data.csv", "data.csv"]
    default_file = next((p for p in default_paths if os.path.exists(p)), "../data/archive/data.csv")

    file_path = st.text_input("📁 Đường dẫn file CSV", value=default_file)

    if not os.path.exists(file_path):
        st.error(f"❌ Không tìm thấy file")
        st.code("project/\n├── data/archive/\n│   └── data.csv\n└── src/\n    └── dashboard.py")
        st.stop()

    n_clusters = st.slider("🔢 Số phân khúc (K)", 2, 6, 4)

    st.markdown("---")

    if st.button("🚀 Chạy phân tích", use_container_width=True):
        with st.spinner("Đang xử lý..."):
            try:
                rfm_seg, raw_data, model, scaler, features = run_pipeline(file_path, n_clusters)
                st.session_state.update({
                    'data': rfm_seg, 'raw': raw_data, 'run': True
                })
                st.success("✅ Hoàn tất!")
            except Exception as e:
                st.error(f"❌ Lỗi: {e}")
                st.session_state['run'] = False

    if st.session_state.get('run'):
        st.markdown("---")
        csv_data = st.session_state['data'].to_csv(index=True)
        st.download_button(
            "⬇️ Tải kết quả CSV",
            data=csv_data,
            file_name="customer_segments.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.72rem; color:#3d4155; line-height:1.8'>
    <b style='color:#5c6070'>RFM Metrics</b><br>
    · Recency — ngày từ lần mua cuối<br>
    · Frequency — số đơn hàng<br>
    · Monetary — tổng chi tiêu (USD)<br>
    · AvgOrderValue — TB/đơn<br>
    · PurchaseFrequency — ngày giữa 2 lần mua
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# KIỂM TRA DỮ LIỆU
# ─────────────────────────────────────────────
if 'data' not in st.session_state or not st.session_state.get('run'):
    st.markdown("""
    <div style='text-align:center; padding: 6rem 2rem'>
        <div style='font-family: Syne, sans-serif; font-size: 3rem; 
                    font-weight: 800; color: #252836; margin-bottom: 1rem'>🧩</div>
        <div style='font-family: Syne, sans-serif; font-size: 1.5rem; 
                    font-weight: 700; color: #3d4155'>Nhập đường dẫn CSV và nhấn Chạy phân tích</div>
        <div style='color: #3d4155; margin-top: 0.5rem; font-size: 0.9rem'>
            Sử dụng bảng điều khiển bên trái để bắt đầu</div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

df_seg = st.session_state['data']
df_raw = st.session_state['raw']
seg_names = df_seg['SegmentName'].unique()

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style='padding: 1.5rem 0 0.5rem'>
    <div class='hero-title'>Customer Segmentation Dashboard</div>
    <div class='hero-sub'>E-Commerce · RFM Analysis · KMeans Clustering · Behavioural Intelligence</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# KPI ROW
# ─────────────────────────────────────────────
k1, k2, k3, k4, k5, k6 = st.columns(6)

def kpi(col, label, value, delta=None, icon=""):
    delta_html = f"<div class='metric-delta'>▲ {delta}</div>" if delta else ""
    col.markdown(f"""
    <div class='metric-card'>
        <div class='metric-label'>{icon} {label}</div>
        <div class='metric-value'>{value}</div>
        {delta_html}
    </div>
    """, unsafe_allow_html=True)

kpi(k1, "Khách hàng", f"{len(df_seg):,}", icon="👥")
kpi(k2, "Phân khúc", f"{df_seg['SegmentName'].nunique()}", icon="🏷️")
kpi(k3, "Doanh thu TB", f"${df_seg['Monetary'].mean():,.0f}", icon="💰")
kpi(k4, "Đơn TB/khách", f"{df_seg['Frequency'].mean():.1f}", icon="🛒")
kpi(k5, "Tổng doanh thu", f"${df_seg['Monetary'].sum()/1e6:.1f}M", icon="📈")
kpi(k6, "Recency TB", f"{df_seg['Recency'].mean():.0f}d", icon="📅")

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS CHÍNH
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Tổng quan",
    "🔬 Phân tích hành vi",
    "🗺️ Trực quan hóa",
    "📅 Xu hướng thời gian",
    "🎯 Chiến lược Marketing"
])

# ══════════════════════════════════════════════
# TAB 1 – TỔNG QUAN
# ══════════════════════════════════════════════
with tab1:
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("<div class='section-header'>Phân bố khách hàng</div>", unsafe_allow_html=True)
        fig_pie = px.pie(
            df_seg, names='SegmentName',
            hole=0.55, color_discrete_sequence=COLOR_SEQ,
            title="Tỷ lệ % từng phân khúc"
        )
        fig_pie.update_traces(
            textposition='outside', textinfo='percent+label',
            marker=dict(line=dict(color='#0d0f14', width=2))
        )
        fig_pie.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_r:
        st.markdown("<div class='section-header'>Doanh thu & Khách hàng</div>", unsafe_allow_html=True)
        summary = df_seg.groupby('SegmentName').agg(
            Customers=('Monetary', 'count'),
            Revenue=('Monetary', 'sum'),
            AvgRevenue=('Monetary', 'mean')
        ).reset_index().sort_values('Revenue', ascending=True)

        fig_grouped = make_subplots(specs=[[{"secondary_y": True}]])
        fig_grouped.add_trace(
            go.Bar(name="Tổng doanh thu", x=summary['Revenue'],
                   y=summary['SegmentName'], orientation='h',
                   marker_color=COLOR_SEQ[0], opacity=0.85),
            secondary_y=False
        )
        fig_grouped.add_trace(
            go.Scatter(name="Số khách hàng", x=summary['Customers'],
                       y=summary['SegmentName'], mode='markers+lines',
                       marker=dict(color=COLOR_SEQ[2], size=10),
                       line=dict(color=COLOR_SEQ[2], width=2, dash='dot')),
            secondary_y=True
        )
        fig_grouped.update_layout(title="Doanh thu vs Số khách", **PLOTLY_LAYOUT)
        fig_grouped.update_xaxes(title_text="Doanh thu (USD)")
        fig_grouped.update_yaxes(title_text="Số khách", secondary_y=True)
        st.plotly_chart(fig_grouped, use_container_width=True)

    # Bảng tóm tắt phân khúc
    st.markdown("<div class='section-header'>Bảng tổng hợp chỉ số theo phân khúc</div>", unsafe_allow_html=True)
    summary_full = df_seg.groupby('SegmentName').agg(
        Số_khách=('Monetary', 'count'),
        Recency_TB=('Recency', 'mean'),
        Frequency_TB=('Frequency', 'mean'),
        Monetary_TB=('Monetary', 'mean'),
        Tổng_DT=('Monetary', 'sum'),
        AOV_TB=('AvgOrderValue', 'mean'),
        PF_TB=('PurchaseFrequency', 'mean')
    ).round(1).reset_index()
    summary_full.columns = [
        'Phân khúc', 'Số KH', 'Recency TB (ngày)',
        'Đơn TB', 'Chi tiêu TB ($)', 'Tổng DT ($)', 'AOV TB ($)', 'PF TB (ngày)'
    ]
    st.dataframe(summary_full, use_container_width=True, hide_index=True)

# ══════════════════════════════════════════════
# TAB 2 – PHÂN TÍCH HÀNH VI
# ══════════════════════════════════════════════
with tab2:
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("<div class='section-header'>Boxplot phân bố chỉ số</div>", unsafe_allow_html=True)
        metric_choice = st.selectbox(
            "Chọn chỉ số",
            ['Monetary', 'Frequency', 'Recency', 'AvgOrderValue', 'PurchaseFrequency', 'TotalQuantity'],
            format_func=lambda x: {
                'Monetary': '💰 Tổng chi tiêu',
                'Frequency': '🛒 Số đơn hàng',
                'Recency': '📅 Ngày không mua',
                'AvgOrderValue': '💵 Giá trị đơn TB',
                'PurchaseFrequency': '⏱️ Tần suất mua',
                'TotalQuantity': '📦 Tổng số lượng SP'
            }[x]
        )
        fig_box = px.violin(
            df_seg, x='SegmentName', y=metric_choice,
            color='SegmentName', box=True, points=False,
            color_discrete_sequence=COLOR_SEQ,
            title=f"Phân bố {metric_choice} theo phân khúc"
        )
        fig_box.update_layout(**PLOTLY_LAYOUT)
        fig_box.update_layout(showlegend=False)
        st.plotly_chart(fig_box, use_container_width=True)

    with col_b:
        st.markdown("<div class='section-header'>Radar chart – đặc điểm phân khúc</div>", unsafe_allow_html=True)
        radar_metrics = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'PurchaseFrequency']
        seg_profile = df_seg.groupby('SegmentName')[radar_metrics].mean()
        scaler_mm = MinMaxScaler()
        seg_normalized = pd.DataFrame(
            scaler_mm.fit_transform(seg_profile),
            index=seg_profile.index, columns=radar_metrics
        )
        # Invert Recency (thấp = tốt → cao trên radar)
        seg_normalized['Recency'] = 1 - seg_normalized['Recency']
        # Invert PurchaseFrequency (thấp = tốt)
        seg_normalized['PurchaseFrequency'] = 1 - seg_normalized['PurchaseFrequency']

        fig_radar = go.Figure()
        cats = radar_metrics + [radar_metrics[0]]
        for i, seg in enumerate(seg_normalized.index):
            vals = seg_normalized.loc[seg].tolist() + [seg_normalized.loc[seg, radar_metrics[0]]]
            fig_radar.add_trace(go.Scatterpolar(
                r=vals, theta=cats, fill='toself',
                name=seg, opacity=0.65,
                line=dict(color=COLOR_SEQ[i % len(COLOR_SEQ)], width=2),
                fillcolor=COLOR_SEQ[i % len(COLOR_SEQ)]
            ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor='rgba(0,0,0,0)',
                radialaxis=dict(
                    visible=True, gridcolor='#252836',
                    linecolor='#252836', tickfont=dict(color='#5c6070', size=9)
                ),
                angularaxis=dict(gridcolor='#252836', linecolor='#252836')
            ),
            title="Radar: Hành vi đa chiều (đã chuẩn hóa)",
            **PLOTLY_LAYOUT
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # Heatmap
    st.markdown("<div class='section-header'>Heatmap đặc điểm trung bình</div>", unsafe_allow_html=True)
    seg_heat = df_seg.groupby('SegmentName').agg({
        'Recency': 'mean', 'Frequency': 'mean', 'Monetary': 'mean',
        'AvgOrderValue': 'mean', 'PurchaseFrequency': 'mean',
        'TotalQuantity': 'mean', 'UniqueProducts': 'mean'
    }).round(1)
    scaler_h = MinMaxScaler()
    heat_norm = pd.DataFrame(
        scaler_h.fit_transform(seg_heat), index=seg_heat.index, columns=seg_heat.columns
    )
    fig_heat = px.imshow(
        heat_norm.T, text_auto=".2f", aspect="auto",
        color_continuous_scale='Purples',
        title="Bản đồ nhiệt – đặc điểm chuẩn hóa (0–1)",
        labels=dict(x="Phân khúc", y="Chỉ số", color="Score")
    )
    fig_heat.update_layout(**PLOTLY_LAYOUT)
    fig_heat.update_coloraxes(colorbar=dict(tickfont=dict(color='#9ca3af')))
    st.plotly_chart(fig_heat, use_container_width=True)

    # Histogram phân phối Monetary
    st.markdown("<div class='section-header'>Phân phối chi tiêu theo phân khúc</div>", unsafe_allow_html=True)
    fig_hist = px.histogram(
        df_seg, x='Monetary', color='SegmentName',
        nbins=60, barmode='overlay', opacity=0.65,
        color_discrete_sequence=COLOR_SEQ,
        title="Histogram: Phân phối tổng chi tiêu (USD)",
        log_y=True
    )
    fig_hist.update_layout(**PLOTLY_LAYOUT)
    st.plotly_chart(fig_hist, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 3 – TRỰC QUAN HÓA CỤM
# ══════════════════════════════════════════════
with tab3:
    col_p, col_q = st.columns([3, 1])

    with col_q:
        st.markdown("<div class='section-header'>Cài đặt PCA</div>", unsafe_allow_html=True)
        x_feat = st.selectbox("Trục X", ['PC1', 'PC2', 'PC3'], index=0)
        y_feat = st.selectbox("Trục Y", ['PC1', 'PC2', 'PC3'], index=1)
        size_feat = st.selectbox(
            "Kích thước điểm",
            ['Monetary', 'Frequency', 'AvgOrderValue']
        )

    # Tính PCA
    feats_pca = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'PurchaseFrequency']
    X_pca = StandardScaler().fit_transform(df_seg[feats_pca])
    pca3 = PCA(n_components=3)
    comp = pca3.fit_transform(X_pca)
    df_pca = df_seg.copy()
    df_pca['PC1'] = comp[:, 0]
    df_pca['PC2'] = comp[:, 1]
    df_pca['PC3'] = comp[:, 2]
    var_exp = pca3.explained_variance_ratio_ * 100

    with col_p:
        st.markdown("<div class='section-header'>Không gian phân cụm (PCA)</div>", unsafe_allow_html=True)
        fig_scatter = px.scatter(
            df_pca, x=x_feat, y=y_feat,
            color='SegmentName', size=size_feat,
            hover_data=['Monetary', 'Frequency', 'Recency', 'AvgOrderValue'],
            title=f"PCA Scatter — {x_feat} vs {y_feat}  (var: {var_exp[0]:.1f}% / {var_exp[1]:.1f}% / {var_exp[2]:.1f}%)",
            opacity=0.7, size_max=14,
            color_discrete_sequence=COLOR_SEQ
        )
        fig_scatter.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_scatter, use_container_width=True)

    # 3D scatter
    st.markdown("<div class='section-header'>Không gian 3D</div>", unsafe_allow_html=True)
    fig_3d = px.scatter_3d(
        df_pca, x='PC1', y='PC2', z='PC3',
        color='SegmentName', size='Monetary',
        opacity=0.65, size_max=10,
        color_discrete_sequence=COLOR_SEQ,
        title="PCA 3D — Phân tách phân khúc trong không gian 3 chiều"
    )
    fig_3d.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='DM Sans', color='#9ca3af'),
        scene=dict(
            bgcolor='#0d0f14',
            xaxis=dict(backgroundcolor='#0d0f14', gridcolor='#252836', color='#5c6070'),
            yaxis=dict(backgroundcolor='#0d0f14', gridcolor='#252836', color='#5c6070'),
            zaxis=dict(backgroundcolor='#0d0f14', gridcolor='#252836', color='#5c6070')
        ),
        height=600,
        margin=dict(l=0, r=0, t=50, b=0)
    )
    st.plotly_chart(fig_3d, use_container_width=True)

    # Variance explained
    st.markdown("<div class='section-header'>Phương sai giải thích được (PCA)</div>", unsafe_allow_html=True)
    pca_full = PCA(n_components=len(feats_pca))
    pca_full.fit(X_pca)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_ * 100)
    fig_var = go.Figure()
    fig_var.add_trace(go.Bar(
        x=[f'PC{i+1}' for i in range(len(feats_pca))],
        y=pca_full.explained_variance_ratio_ * 100,
        name='Từng PC', marker_color=COLOR_SEQ[0], opacity=0.8
    ))
    fig_var.add_trace(go.Scatter(
        x=[f'PC{i+1}' for i in range(len(feats_pca))],
        y=cumvar, name='Tích lũy', mode='lines+markers',
        line=dict(color=COLOR_SEQ[2], width=2),
        marker=dict(size=8)
    ))
    fig_var.update_layout(title="Phương sai giải thích được theo PC", **PLOTLY_LAYOUT)
    st.plotly_chart(fig_var, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 4 – XU HƯỚNG THỜI GIAN
# ══════════════════════════════════════════════
with tab4:
    st.markdown("<div class='section-header'>Doanh thu theo tháng</div>", unsafe_allow_html=True)

    df_raw2 = df_raw.copy()
    df_raw2['YearMonth'] = df_raw2['InvoiceDate'].dt.to_period('M').astype(str)
    monthly = df_raw2.groupby('YearMonth').agg(
        Revenue=('TotalAmount', 'sum'),
        Orders=('InvoiceNo', 'nunique'),
        Customers=('CustomerID', 'nunique')
    ).reset_index()

    fig_monthly = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                 subplot_titles=("Doanh thu (USD)", "Số đơn hàng"),
                                 vertical_spacing=0.1)
    fig_monthly.add_trace(
        go.Scatter(x=monthly['YearMonth'], y=monthly['Revenue'],
                   fill='tozeroy', name='Doanh thu',
                   line=dict(color=COLOR_SEQ[0], width=2),
                   fillcolor='rgba(124,106,247,0.15)'),
        row=1, col=1
    )
    fig_monthly.add_trace(
        go.Bar(x=monthly['YearMonth'], y=monthly['Orders'],
               name='Số đơn', marker_color=COLOR_SEQ[1], opacity=0.7),
        row=2, col=1
    )
    fig_monthly.update_layout(
        title="Xu hướng doanh thu & đơn hàng theo tháng",
        **PLOTLY_LAYOUT, height=480
    )
    fig_monthly.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    for row in [1, 2]:
        fig_monthly.update_xaxes(gridcolor='#1e2130', row=row, col=1)
        fig_monthly.update_yaxes(gridcolor='#1e2130', row=row, col=1)
    st.plotly_chart(fig_monthly, use_container_width=True)

    # Doanh thu theo ngày trong tuần
    col_w1, col_w2 = st.columns(2)

    with col_w1:
        st.markdown("<div class='section-header'>Doanh thu theo ngày trong tuần</div>", unsafe_allow_html=True)
        df_raw2['DayOfWeek'] = df_raw2['InvoiceDate'].dt.day_name()
        dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        dow = df_raw2.groupby('DayOfWeek')['TotalAmount'].sum().reindex(dow_order).reset_index()
        fig_dow = px.bar(
            dow, x='DayOfWeek', y='TotalAmount',
            color='TotalAmount', color_continuous_scale='Purples',
            title="Tổng doanh thu theo ngày trong tuần"
        )
        fig_dow.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_dow, use_container_width=True)

    with col_w2:
        st.markdown("<div class='section-header'>Doanh thu theo giờ trong ngày</div>", unsafe_allow_html=True)
        df_raw2['Hour'] = df_raw2['InvoiceDate'].dt.hour
        hourly = df_raw2.groupby('Hour')['TotalAmount'].sum().reset_index()
        fig_hour = px.area(
            hourly, x='Hour', y='TotalAmount',
            title="Phân bố doanh thu theo khung giờ",
            color_discrete_sequence=[COLOR_SEQ[2]]
        )
        fig_hour.update_traces(fill='tozeroy', fillcolor='rgba(52,211,153,0.15)',
                               line=dict(color=COLOR_SEQ[2], width=2))
        fig_hour.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_hour, use_container_width=True)

    # Top sản phẩm
    st.markdown("<div class='section-header'>Top 15 sản phẩm bán chạy nhất</div>", unsafe_allow_html=True)
    top_prod = (df_raw2.groupby('Description')['TotalAmount'].sum()
                .sort_values(ascending=False).head(15).reset_index())
    fig_top = px.bar(
        top_prod.sort_values('TotalAmount'), x='TotalAmount', y='Description',
        orientation='h', color='TotalAmount',
        color_continuous_scale='Blues',
        title="Top 15 sản phẩm theo doanh thu"
    )
    fig_top.update_layout(**PLOTLY_LAYOUT, height=450)
    st.plotly_chart(fig_top, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 5 – CHIẾN LƯỢC MARKETING
# ══════════════════════════════════════════════
with tab5:
    st.markdown("""
    <div style='background: linear-gradient(135deg, #12111f, #1a1730);
                border: 1px solid #2d2850; border-radius: 14px;
                padding: 1.2rem 1.5rem; margin-bottom: 1.5rem'>
        <div style='font-family: Syne, sans-serif; font-weight: 700; font-size: 1rem; color: #a78bfa'>
            📌 Phương pháp RFM-Based Marketing Strategy
        </div>
        <div style='font-size: 0.83rem; color: #7c8194; margin-top: 0.5rem; line-height: 1.8'>
            Chiến lược được sinh tự động dựa trên đặc điểm <b style='color:#c8cadb'>Recency</b>, 
            <b style='color:#c8cadb'>Frequency</b> và <b style='color:#c8cadb'>Monetary</b> 
            của từng phân khúc. Mục tiêu: tối đa hóa CLV (Customer Lifetime Value) và giảm Churn Rate.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Tính đặc điểm từng phân khúc
    seg_stats = df_seg.groupby('SegmentName').agg(
        count=('Monetary', 'count'),
        recency=('Recency', 'mean'),
        frequency=('Frequency', 'mean'),
        monetary=('Monetary', 'mean'),
        aov=('AvgOrderValue', 'mean'),
        pf=('PurchaseFrequency', 'mean')
    ).round(1)

    total_customers = len(df_seg)
    total_revenue = df_seg['Monetary'].sum()

    for seg in seg_stats.index:
        r = seg_stats.loc[seg, 'recency']
        f = seg_stats.loc[seg, 'frequency']
        m = seg_stats.loc[seg, 'monetary']
        aov = seg_stats.loc[seg, 'aov']
        pf = seg_stats.loc[seg, 'pf']
        cnt = seg_stats.loc[seg, 'count']
        rev_share = df_seg[df_seg['SegmentName'] == seg]['Monetary'].sum() / total_revenue * 100
        cust_share = cnt / total_customers * 100

        # Xác định loại phân khúc
        if r < 30 and f > 5 and m > 1000:
            tag = "🟣 VIP"
            tag_class = "tag-vip"
            priority = "🔴 Ưu tiên CAO"
            color_accent = "#7c6af7"
            strategies = [
                ("💎 Loyalty Program nâng cao", "Tạo tier VIP riêng với quyền lợi độc quyền: early access sản phẩm mới, free shipping, tặng quà sinh nhật. Mục tiêu giữ chân dài hạn."),
                ("🤝 Upsell & Cross-sell thông minh", f"Gợi ý sản phẩm premium/bundle. AOV hiện tại ${aov:.0f} — nhắm mục tiêu tăng thêm 20–30% qua bundling strategy."),
                ("📣 Brand Ambassador", "Mời tham gia chương trình referral. Khách VIP có mạng lưới xã hội mạnh, giảm CAC đáng kể qua word-of-mouth."),
                ("🎯 Personalization", f"Email/SMS cá nhân hóa với lịch sử mua hàng {f:.0f} đơn. Đề xuất sản phẩm dựa trên pattern mua trước đó.")
            ]
        elif r < 60 and m > 500:
            tag = "🟢 Trung thành"
            tag_class = "tag-loyal"
            priority = "🟡 Ưu tiên TRUNG BÌNH-CAO"
            color_accent = "#34d399"
            strategies = [
                ("⬆️ Upgrade lên VIP", f"Thiết kế lộ trình rõ ràng để nhóm này đạt tier VIP. Ví dụ: 'Mua thêm ${1000-m:.0f} để đạt VIP năm nay'."),
                ("🔁 Tăng tần suất mua", f"Recency {r:.0f} ngày còn tốt. Gửi nhắc nhở mua hàng tự động khi gần {pf:.0f} ngày kể từ lần mua cuối."),
                ("🎁 Reward tiến độ", "Chương trình điểm tích lũy kích thích mua định kỳ. Bonus điểm x2 cho giao dịch cuối tháng."),
                ("📊 Review & Rating", "Nhờ viết đánh giá sản phẩm → tăng trust cho site, tặng coupon đổi lại.")
            ]
        elif r > 180:
            tag = "🔴 Rời bỏ"
            tag_class = "tag-risk"
            priority = "🔴 Ưu tiên CAO (Win-back)"
            color_accent = "#f87171"
            strategies = [
                ("📧 Win-back Campaign", f"Chiến dịch email 3 bước: (1) 'Chúng tôi nhớ bạn' + ưu đãi 15%, (2) sau 7 ngày + 20% nếu chưa mua, (3) sau 14 ngày + quà tặng. Recency TB {r:.0f} ngày — cần hành động ngay."),
                ("💸 Ưu đãi phục hồi mạnh", "Discount 25–30% cho lần mua tiếp theo. ROI thường dương vì chi phí re-engage thấp hơn acquire khách mới."),
                ("🔍 Phân tích nguyên nhân rời bỏ", "Khảo sát ngắn 3 câu hỏi qua email để hiểu lý do. Data này giá trị để cải thiện sản phẩm/dịch vụ."),
                ("🗑️ Làm sạch danh sách", "Sau 3 lần win-back thất bại → chuyển sang list 'dormant'. Dừng gửi marketing để giảm unsubscribe rate.")
            ]
        elif f <= 2:
            tag = "🔵 Mới/Thử"
            tag_class = "tag-new"
            priority = "🟡 Ưu tiên TRUNG BÌNH (Nurture)"
            color_accent = "#38bdf8"
            strategies = [
                ("🚀 Onboarding Journey", "Email sequence 5 bước trong 30 ngày đầu: giới thiệu thương hiệu, bestseller, social proof, ưu đãi lần 2, khảo sát satisfaction."),
                ("🛍️ Kích hoạt đơn hàng thứ 2", f"AOV ${aov:.0f} — gửi voucher hết hạn sau 14 ngày cho đơn hàng tiếp theo. Khách mua lần 2 có xác suất retention cao hơn 4x."),
                ("📱 Remarketing đa kênh", "Pixel tracking + Google/Facebook retargeting cho sản phẩm đã xem. Nhắc nhở nhẹ nhàng không spam."),
                ("⭐ Social Proof", "Hiển thị review, số người đã mua, bestseller badge → giảm friction cho lần mua tiếp theo.")
            ]
        else:
            tag = "⚪ Phổ thông"
            tag_class = "tag-new"
            priority = "🟢 Ưu tiên THẤP-TRUNG BÌNH"
            color_accent = "#94a3b8"
            strategies = [
                ("📈 Segmentation sâu hơn", "Nhóm này có hành vi đa dạng — nên phân tích thêm để tách thành sub-segment rõ hơn."),
                ("💡 Tăng AOV qua bundling", f"AOV hiện ${aov:.0f}. Đề xuất bundle 'mua 2 tặng 1' hoặc 'mua thêm ${50} miễn phí ship' để tăng giá trị mỗi đơn."),
                ("📬 Newsletter định kỳ", "Duy trì engagement qua newsletter hàng tuần với content hữu ích (tips, trends) không chỉ quảng cáo."),
                ("🏷️ Flash sale", "Nhóm nhạy cảm với giá — flash sale 24h hiệu quả để kích hoạt mua hàng.")
            ]

        # Render card
        st.markdown(f"""
        <div style='background: #16181f; border: 1px solid #252836;
                    border-left: 3px solid {color_accent}; border-radius: 12px;
                    padding: 1.3rem 1.5rem; margin-bottom: 1.2rem'>
            <div style='display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.8rem; flex-wrap: wrap; gap: 0.5rem'>
                <div>
                    <span style='font-family: Syne, sans-serif; font-size: 1.05rem; font-weight: 800; color: #e8eaf0'>{seg}</span>
                    <span style='font-size: 0.78rem; color: {color_accent}; margin-left: 0.5rem'>{tag}</span>
                </div>
                <div style='text-align: right'>
                    <span style='font-size: 0.75rem; color: #5c6070'>
                        {cnt:,} KH ({cust_share:.1f}%) · {rev_share:.1f}% doanh thu · {priority}
                    </span>
                </div>
            </div>
            <div style='display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.5rem; margin-bottom: 1rem'>
                <div style='background: #0d0f14; border-radius: 8px; padding: 0.5rem 0.7rem; text-align: center'>
                    <div style='font-size: 0.68rem; color: #5c6070; text-transform: uppercase'>Recency</div>
                    <div style='font-family: Syne, sans-serif; font-size: 1.1rem; color: #e8eaf0; font-weight: 700'>{r:.0f}d</div>
                </div>
                <div style='background: #0d0f14; border-radius: 8px; padding: 0.5rem 0.7rem; text-align: center'>
                    <div style='font-size: 0.68rem; color: #5c6070; text-transform: uppercase'>Frequency</div>
                    <div style='font-family: Syne, sans-serif; font-size: 1.1rem; color: #e8eaf0; font-weight: 700'>{f:.1f}</div>
                </div>
                <div style='background: #0d0f14; border-radius: 8px; padding: 0.5rem 0.7rem; text-align: center'>
                    <div style='font-size: 0.68rem; color: #5c6070; text-transform: uppercase'>Monetary</div>
                    <div style='font-family: Syne, sans-serif; font-size: 1.1rem; color: #e8eaf0; font-weight: 700'>${m:,.0f}</div>
                </div>
                <div style='background: #0d0f14; border-radius: 8px; padding: 0.5rem 0.7rem; text-align: center'>
                    <div style='font-size: 0.68rem; color: #5c6070; text-transform: uppercase'>AOV</div>
                    <div style='font-family: Syne, sans-serif; font-size: 1.1rem; color: #e8eaf0; font-weight: 700'>${aov:.0f}</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

        for strat_title, strat_desc in strategies:
            st.markdown(f"""
            <div style='background: #0d0f14; border-radius: 8px; padding: 0.7rem 1rem; margin-bottom: 0.5rem'>
                <div style='font-size: 0.83rem; font-weight: 600; color: #c8cadb; margin-bottom: 0.2rem'>{strat_title}</div>
                <div style='font-size: 0.78rem; color: #6b7280; line-height: 1.6'>{strat_desc}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # Tóm tắt ngân sách marketing
    st.markdown("<div class='section-header'>Phân bổ ngân sách Marketing đề xuất</div>", unsafe_allow_html=True)
    budget_data = df_seg.groupby('SegmentName').agg(
        Revenue=('Monetary', 'sum'), Count=('Monetary', 'count')
    ).reset_index()
    budget_data['Budget_Weight'] = budget_data['Revenue'] / budget_data['Revenue'].sum() * 100

    fig_budget = px.treemap(
        budget_data, path=['SegmentName'], values='Revenue',
        color='Budget_Weight', color_continuous_scale='Purples',
        title="Treemap: Phân bổ ngân sách theo tỷ lệ doanh thu",
        hover_data=['Count']
    )
    fig_budget.update_layout(**PLOTLY_LAYOUT)
    fig_budget.update_traces(textfont=dict(family='Syne', size=13))
    st.plotly_chart(fig_budget, use_container_width=True)

    # Bảng lọc khách hàng
    st.markdown("<div class='section-header'>Danh sách khách hàng theo phân khúc</div>", unsafe_allow_html=True)
    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        selected_segs = st.multiselect(
            "Lọc phân khúc",
            options=list(df_seg['SegmentName'].unique()),
            default=list(df_seg['SegmentName'].unique()[:2])
        )
    with col_f2:
        top_n = st.number_input("Hiển thị tối đa", min_value=10, max_value=500, value=100, step=10)

    if selected_segs:
        flt = df_seg[df_seg['SegmentName'].isin(selected_segs)].reset_index()
        cols = ['CustomerID', 'SegmentName', 'Recency', 'Frequency', 'Monetary',
                'AvgOrderValue', 'TotalQuantity', 'UniqueProducts'] \
               if 'CustomerID' in flt.columns else \
               ['SegmentName', 'Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'TotalQuantity']
        st.dataframe(flt[cols].head(top_n), use_container_width=True, hide_index=True)