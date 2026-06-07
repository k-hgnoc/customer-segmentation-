# customer_segmentation_pipeline.py
import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from scipy import stats
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib.patches import Patch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend (safe for scripts)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# THIẾT LẬP STYLE CHUNG CHO BIỂU ĐỒ
# ─────────────────────────────────────────────
PALETTE   = ['#7c6af7', '#38bdf8', '#34d399', '#f472b6', '#fb923c', '#a3e635']
BG_DARK   = '#0d0f14'
BG_PANEL  = '#16181f'
TEXT_CLR  = '#c8cadb'
GRID_CLR  = '#252836'

def _apply_dark_style(fig, axes=None):
    """Áp dụng dark-theme chung cho figure matplotlib."""
    fig.patch.set_facecolor(BG_DARK)
    if axes is None:
        axes = fig.get_axes()
    if not hasattr(axes, '__iter__'):
        axes = [axes]
    for ax in axes:
        ax.set_facecolor(BG_PANEL)
        ax.tick_params(colors=TEXT_CLR)
        ax.xaxis.label.set_color(TEXT_CLR)
        ax.yaxis.label.set_color(TEXT_CLR)
        ax.title.set_color(TEXT_CLR)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_CLR)
        ax.grid(color=GRID_CLR, linestyle='--', linewidth=0.5, alpha=0.7)
    return fig


def _save(fig, filename, tight=True):
    """Lưu figure và đóng để giải phóng bộ nhớ."""
    if tight:
        try:
            fig.savefig(filename, dpi=150, bbox_inches='tight',
                        facecolor=fig.get_facecolor())
        except Exception:
            # fallback nếu bbox_inches='tight' crash (matplotlib bug trên Windows)
            fig.savefig(filename, dpi=150,
                        facecolor=fig.get_facecolor())
    else:
        fig.savefig(filename, dpi=150,
                    facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"   💾 Đã lưu: {filename}")

# -------------------------------
# 1. Đọc và làm sạch dữ liệu
# -------------------------------
def load_and_clean_data(filepath):
    """
    Đọc file CSV từ đường dẫn, xử lý encoding và làm sạch dữ liệu.
    Trả về (df_cleaned, df_raw_original) để phân tích missing value.
    """
    print(f"Đang đọc file: {filepath}")
    
    # Thử các encoding khác nhau
    encodings = ['latin1', 'iso-8859-1', 'cp1252', 'utf-8']
    df = None
    
    for enc in encodings:
        try:
            df = pd.read_csv(filepath, encoding=enc)
            print(f"Đọc thành công với encoding: {enc}")
            break
        except:
            continue
    
    if df is None:
        raise Exception("Không thể đọc file với bất kỳ encoding nào")
    
    print(f"Kích thước dữ liệu ban đầu: {df.shape}")

    # ── Lưu lại bản GỐC trước khi làm sạch để vẽ missing value ──
    df_original = df.copy()
    
    # Kiểm tra các cột cần thiết
    required_cols = ['InvoiceNo', 'StockCode', 'Quantity', 'InvoiceDate', 'UnitPrice', 'CustomerID']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        print(f"Cảnh báo: Thiếu các cột {missing_cols}")
        print(f"Các cột hiện có: {df.columns.tolist()}")
    
    # Chỉ giữ giao dịch thành công (bỏ giao dịch hủy có 'C' trong InvoiceNo)
    if 'InvoiceNo' in df.columns:
        df = df[~df['InvoiceNo'].astype(str).str.contains('C', na=False)]
    
    # Bỏ dòng có CustomerID null
    if 'CustomerID' in df.columns:
        df = df.dropna(subset=['CustomerID'])
        df['CustomerID'] = df['CustomerID'].astype(int)
    
    # Bỏ Quantity <=0 hoặc UnitPrice <=0
    if 'Quantity' in df.columns and 'UnitPrice' in df.columns:
        df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    
    # Tính tổng tiền mỗi dòng
    if 'Quantity' in df.columns and 'UnitPrice' in df.columns:
        df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
    
    # Chuyển InvoiceDate sang datetime
    if 'InvoiceDate' in df.columns:
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    
    print(f"Kích thước dữ liệu sau khi làm sạch: {df.shape}")
    
    return df, df_original   # (df_cleaned, df_trước_khi_làm_sạch)

# ══════════════════════════════════════════════════════════
# VIZ-1  Missing Value Analysis
# ══════════════════════════════════════════════════════════
def plot_missing_values(df_original, output_dir='.'):
    """
    Sinh 2 biểu đồ phân tích missing value từ dữ liệu GỐC (trước làm sạch):
      - Bar chart: số dòng NaN và % theo từng cột
      - Heatmap: vị trí NaN (sample 500 dòng)
    """
    print("\n📊 [VIZ-1] Vẽ biểu đồ Missing Value...")

    miss_count = df_original.isnull().sum().sort_values(ascending=False)
    miss_pct   = (miss_count / len(df_original) * 100).round(2)
    miss_df    = pd.DataFrame({'count': miss_count, 'pct': miss_pct})
    miss_df    = miss_df[miss_df['count'] > 0]

    print(f"   📋 Tổng số dòng dữ liệu gốc: {len(df_original):,}")
    if miss_df.empty:
        print("   ✅ Không có cột nào bị missing value")
    else:
        print("   Các cột có NaN:")
        for col, row in miss_df.iterrows():
            print(f"      {col}: {row['count']:,} dòng ({row['pct']:.2f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    _apply_dark_style(fig, axes)

    if miss_df.empty:
        # Không có NaN nào → vẽ thông báo
        for ax in axes:
            ax.text(0.5, 0.5, '✅ Không có Missing Value\ntrong dữ liệu gốc',
                    ha='center', va='center', color=TEXT_CLR, fontsize=13,
                    transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
    else:
        # Bar chart: % NaN
        ax1 = axes[0]
        colors = [PALETTE[i % len(PALETTE)] for i in range(len(miss_df))]
        bars = ax1.barh(miss_df.index, miss_df['pct'], color=colors, edgecolor='none')
        for bar, (col, row) in zip(bars, miss_df.iterrows()):
            ax1.text(row['pct'] + 0.2, bar.get_y() + bar.get_height() / 2,
                     f"{row['pct']:.1f}%  ({row['count']:,} dòng)",
                     va='center', color=TEXT_CLR, fontsize=9)
        ax1.set_xlabel('Tỷ lệ NaN (%)', color=TEXT_CLR)
        ax1.set_title('Tỷ lệ Missing Value theo cột\n(dữ liệu gốc, trước làm sạch)',
                      color=TEXT_CLR, fontweight='bold')
        ax1.invert_yaxis()
        # Padding bên phải để label không bị cắt — tính trên giá trị thực
        max_pct = miss_df['pct'].max()
        ax1.set_xlim(0, max_pct * 1.6 if max_pct > 0 else 1)

        # Heatmap vị trí NaN
        ax2 = axes[1]
        sample = df_original[miss_df.index].isnull().sample(
            min(500, len(df_original)), random_state=42)
        sns.heatmap(sample.T, cmap='RdPu', ax=ax2, cbar=False,
                    linewidths=0, yticklabels=True)
        ax2.set_title('Vị trí NaN (mẫu 500 dòng)', color=TEXT_CLR, fontweight='bold')
        ax2.tick_params(colors=TEXT_CLR)
        ax2.set_facecolor(BG_PANEL)

    fig.suptitle('Phân tích Missing Value – Dữ liệu GỐC (chưa làm sạch)',
                 color=TEXT_CLR, fontsize=13, fontweight='bold')

    _save(fig, os.path.join(output_dir, 'viz1_missing_values.png'))


# ══════════════════════════════════════════════════════════
# VIZ-2  Boxplot & Histogram trước/sau Log-transform
# ══════════════════════════════════════════════════════════
def plot_distribution_before_after_log(rfm, output_dir='.'):
    """
    Với 3 chỉ số Recency, Frequency, Monetary:
      - Hàng trên : Boxplot  (trước | sau log)
      - Hàng dưới : Histogram (trước | sau log)
    """
    print("\n📊 [VIZ-2] Boxplot & Histogram trước/sau Log-transform...")

    metrics = ['Recency', 'Frequency', 'Monetary']
    labels  = ['Recency (ngày)', 'Frequency (đơn)', 'Monetary ($)']

    fig = plt.figure(figsize=(18, 10), facecolor=BG_DARK,
                     layout='constrained')
    gs  = gridspec.GridSpec(2, 6, figure=fig, hspace=0.45, wspace=0.4)

    for col_idx, (met, lbl) in enumerate(zip(metrics, labels)):
        raw_data = rfm[met].dropna()
        log_data = np.log1p(raw_data)

        # ── Boxplot (trước) ──
        ax_b_raw = fig.add_subplot(gs[0, col_idx * 2])
        ax_b_raw.boxplot(raw_data, patch_artist=True,
                         boxprops=dict(facecolor=PALETTE[col_idx], alpha=0.7),
                         medianprops=dict(color='white', linewidth=2),
                         whiskerprops=dict(color=TEXT_CLR),
                         capprops=dict(color=TEXT_CLR),
                         flierprops=dict(marker='o', color=PALETTE[col_idx],
                                         alpha=0.3, markersize=3))
        ax_b_raw.set_title(f'{lbl}\n(Gốc)', color=TEXT_CLR, fontsize=9, fontweight='bold')
        ax_b_raw.set_xticklabels([])
        _apply_dark_style(fig, [ax_b_raw])

        # ── Boxplot (sau log) ──
        ax_b_log = fig.add_subplot(gs[0, col_idx * 2 + 1])
        ax_b_log.boxplot(log_data, patch_artist=True,
                         boxprops=dict(facecolor=PALETTE[col_idx + 3], alpha=0.7),
                         medianprops=dict(color='white', linewidth=2),
                         whiskerprops=dict(color=TEXT_CLR),
                         capprops=dict(color=TEXT_CLR),
                         flierprops=dict(marker='o', color=PALETTE[col_idx + 3],
                                         alpha=0.3, markersize=3))
        ax_b_log.set_title(f'log1p({met})\n(Log)', color=TEXT_CLR, fontsize=9, fontweight='bold')
        ax_b_log.set_xticklabels([])
        _apply_dark_style(fig, [ax_b_log])

        # ── Histogram (trước) ──
        ax_h_raw = fig.add_subplot(gs[1, col_idx * 2])
        ax_h_raw.hist(raw_data, bins=50, color=PALETTE[col_idx],
                      alpha=0.8, edgecolor='none')
        ax_h_raw.set_xlabel(lbl, color=TEXT_CLR, fontsize=8)
        ax_h_raw.set_ylabel('Số KH', color=TEXT_CLR, fontsize=8)
        _apply_dark_style(fig, [ax_h_raw])

        # ── Histogram (sau log) ──
        ax_h_log = fig.add_subplot(gs[1, col_idx * 2 + 1])
        ax_h_log.hist(log_data, bins=50, color=PALETTE[col_idx + 3],
                      alpha=0.8, edgecolor='none')
        ax_h_log.set_xlabel(f'log1p({met})', color=TEXT_CLR, fontsize=8)
        _apply_dark_style(fig, [ax_h_log])

    fig.suptitle('Phân phối RFM – Trước và Sau Log-transform',
                 color=TEXT_CLR, fontsize=14, fontweight='bold')

    _save(fig, os.path.join(output_dir, 'viz2_distribution_log_transform.png'), tight=False)


# ══════════════════════════════════════════════════════════
# VIZ-3  Boxplot tổng hợp 5 chỉ số sau chuẩn hóa
# ══════════════════════════════════════════════════════════
def plot_normalized_boxplot(rfm, output_dir='.'):
    """
    Boxplot tổng hợp 5 chỉ số RFM+ sau StandardScaler
    (tất cả trên cùng 1 axes để dễ so sánh)
    """
    print("\n📊 [VIZ-3] Boxplot 5 chỉ số sau chuẩn hóa...")

    feats = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'PurchaseFrequency']
    X = rfm[feats].dropna().copy()
    X_scaled = pd.DataFrame(StandardScaler().fit_transform(X), columns=feats)

    fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG_DARK)
    _apply_dark_style(fig, [ax])

    bp = ax.boxplot(
        [X_scaled[f] for f in feats],
        patch_artist=True,
        medianprops=dict(color='white', linewidth=2),
        whiskerprops=dict(color=TEXT_CLR),
        capprops=dict(color=TEXT_CLR),
        flierprops=dict(marker='o', alpha=0.2, markersize=3)
    )
    for patch, color in zip(bp['boxes'], PALETTE):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for flier, color in zip(bp['fliers'], PALETTE):
        flier.set_markerfacecolor(color)

    ax.set_xticklabels(['Recency', 'Frequency', 'Monetary', 'AOV', 'PurchaseFreq'],
                       color=TEXT_CLR, fontsize=10)
    ax.axhline(0, color=GRID_CLR, linewidth=1, linestyle='--')
    ax.set_ylabel('Giá trị chuẩn hóa (z-score)', color=TEXT_CLR)
    ax.set_title('Boxplot tổng hợp 5 chỉ số RFM+ sau StandardScaler',
                 color=TEXT_CLR, fontsize=13, fontweight='bold')

    _save(fig, os.path.join(output_dir, 'viz3_normalized_boxplot.png'))


# ══════════════════════════════════════════════════════════
# VIZ-4  Pie + Bar phân bố khách hàng theo phân khúc
# ══════════════════════════════════════════════════════════
def plot_segment_distribution(rfm_seg, output_dir='.'):
    """Pie chart (tỷ lệ %) + Bar chart (số lượng) phân bố phân khúc."""
    print("\n📊 [VIZ-4] Pie & Bar phân bố phân khúc...")

    counts = rfm_seg['SegmentName'].value_counts()
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(counts))]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG_DARK)
    _apply_dark_style(fig, [ax1, ax2])

    # ── Pie ──
    wedges, texts, autotexts = ax1.pie(
        counts.values, labels=counts.index, colors=colors,
        autopct='%1.1f%%', startangle=140,
        pctdistance=0.78,
        wedgeprops=dict(edgecolor=BG_DARK, linewidth=2)
    )
    for t in texts:
        t.set_color(TEXT_CLR)
        t.set_fontsize(9)
    for at in autotexts:
        at.set_color('white')
        at.set_fontsize(8)
        at.set_fontweight('bold')
    # Donut hole
    ax1.add_patch(plt.Circle((0, 0), 0.45, fc=BG_PANEL))
    ax1.text(0, 0, f'{counts.sum():,}\nKH', ha='center', va='center',
             color=TEXT_CLR, fontsize=11, fontweight='bold')
    ax1.set_title('Tỷ lệ % khách hàng theo phân khúc',
                  color=TEXT_CLR, fontweight='bold')

    # ── Bar ──
    bars = ax2.barh(counts.index, counts.values, color=colors,
                    edgecolor='none', height=0.6)
    for bar, val in zip(bars, counts.values):
        ax2.text(val + counts.values.max() * 0.01,
                 bar.get_y() + bar.get_height() / 2,
                 f'{val:,}', va='center', color=TEXT_CLR, fontsize=9)
    ax2.set_xlabel('Số lượng khách hàng', color=TEXT_CLR)
    ax2.set_title('Số lượng khách hàng theo phân khúc',
                  color=TEXT_CLR, fontweight='bold')
    ax2.invert_yaxis()

    fig.suptitle('Phân bố khách hàng sau K-Means', color=TEXT_CLR,
                 fontsize=13, fontweight='bold')

    _save(fig, os.path.join(output_dir, 'viz4_segment_distribution.png'))


# ══════════════════════════════════════════════════════════
# VIZ-5  Pearson Correlation Heatmap
# ══════════════════════════════════════════════════════════
def plot_correlation_heatmap(rfm, output_dir='.'):
    """Heatmap ma trận tương quan Pearson giữa các chỉ số RFM+."""
    print("\n📊 [VIZ-5] Heatmap tương quan Pearson...")

    feats = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue',
             'PurchaseFrequency', 'TotalQuantity', 'UniqueProducts']
    corr = rfm[feats].corr(method='pearson')

    fig, ax = plt.subplots(figsize=(9, 7), facecolor=BG_DARK)
    ax.set_facecolor(BG_PANEL)

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)   # ẩn tam giác trên
    sns.heatmap(
        corr, mask=mask, annot=True, fmt='.2f',
        cmap='coolwarm', center=0,
        linewidths=0.5, linecolor=BG_DARK,
        ax=ax, square=True,
        annot_kws=dict(size=9, color='white'),
        cbar_kws=dict(shrink=0.8)
    )
    ax.set_title('Ma trận tương quan Pearson – Chỉ số RFM+',
                 color=TEXT_CLR, fontsize=13, fontweight='bold', pad=15)
    ax.tick_params(colors=TEXT_CLR, labelsize=9)
    # Colorbar text
    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color=TEXT_CLR)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_CLR)
    fig.patch.set_facecolor(BG_DARK)

    _save(fig, os.path.join(output_dir, 'viz5_correlation_heatmap.png'))


# ══════════════════════════════════════════════════════════
# VIZ-6  Scatter Matrix (Pairplot) tô màu theo phân khúc
# ══════════════════════════════════════════════════════════
def plot_scatter_matrix(rfm_seg, output_dir='.'):
    """
    Pairplot Recency × Frequency × Monetary tô màu theo SegmentName.
    Dùng matplotlib thuần để kiểm soát theme tốt hơn seaborn pairplot.
    """
    print("\n📊 [VIZ-6] Scatter matrix RFM theo phân khúc...")

    cols  = ['Recency', 'Frequency', 'Monetary']
    segs  = rfm_seg['SegmentName'].unique()
    n     = len(cols)

    fig, axes = plt.subplots(n, n, figsize=(12, 11), facecolor=BG_DARK)
    _apply_dark_style(fig, axes.flatten())

    seg_color = {seg: PALETTE[i % len(PALETTE)] for i, seg in enumerate(segs)}

    for row in range(n):
        for col_i in range(n):
            ax = axes[row][col_i]
            if row == col_i:
                # Diagonal: KDE per segment
                for seg in segs:
                    sub = rfm_seg[rfm_seg['SegmentName'] == seg][cols[row]].dropna()
                    if len(sub) > 1:
                        sub.plot.kde(ax=ax, color=seg_color[seg], linewidth=1.8)
                ax.set_ylabel('')
            else:
                for seg in segs:
                    sub = rfm_seg[rfm_seg['SegmentName'] == seg]
                    ax.scatter(sub[cols[col_i]], sub[cols[row]],
                               c=seg_color[seg], s=6, alpha=0.35,
                               label=seg if (row == 0 and col_i == 1) else '')
            # Axis labels chỉ ở cạnh ngoài
            if row == n - 1:
                ax.set_xlabel(cols[col_i], color=TEXT_CLR, fontsize=9)
            if col_i == 0:
                ax.set_ylabel(cols[row], color=TEXT_CLR, fontsize=9)

    # Legend chung
    handles = [plt.Line2D([0], [0], marker='o', color='w',
                           markerfacecolor=seg_color[s], markersize=8, label=s)
               for s in segs]
    fig.legend(handles=handles, loc='upper right', framealpha=0.2,
               labelcolor=TEXT_CLR, fontsize=8, bbox_to_anchor=(1.0, 1.0))

    fig.suptitle('Scatter Matrix – Recency × Frequency × Monetary theo Phân khúc',
                 color=TEXT_CLR, fontsize=12, fontweight='bold')
    fig.subplots_adjust(hspace=0.08, wspace=0.08)

    _save(fig, os.path.join(output_dir, 'viz6_scatter_matrix.png'), tight=False)


# ══════════════════════════════════════════════════════════
# VIZ-8  Scree Plot – Explained Variance Ratio theo từng PC
# ══════════════════════════════════════════════════════════
def plot_scree(rfm, output_dir='.'):
    """
    Scree Plot: Explained Variance Ratio (individual & cumulative) theo từng PC.
    Dùng 5 chỉ số RFM+ sau log-transform + StandardScaler.
    """

    print("\n📊 [VIZ-8] Scree Plot – Explained Variance Ratio...")

    feats = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'PurchaseFrequency']
    X = rfm[feats].dropna().copy()
    X['LogMonetary']  = np.log1p(X['Monetary'])
    X['LogFrequency'] = np.log1p(X['Frequency'])
    final = ['Recency', 'LogFrequency', 'LogMonetary', 'AvgOrderValue', 'PurchaseFrequency']
    X_scaled = StandardScaler().fit_transform(X[final].values)

    pca = PCA(n_components=len(final))
    pca.fit(X_scaled)
    evr  = pca.explained_variance_ratio_
    cumr = np.cumsum(evr)
    pcs  = [f'PC{i+1}' for i in range(len(final))]

    fig, ax1 = plt.subplots(figsize=(9, 5), facecolor=BG_DARK)
    _apply_dark_style(fig, [ax1])

    bars = ax1.bar(pcs, evr * 100, color=PALETTE[0], alpha=0.85,
                   edgecolor='none', width=0.55, label='Variance riêng lẻ (%)')
    for bar, v in zip(bars, evr * 100):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.5,
                 f'{v:.1f}%', ha='center', va='bottom',
                 color=TEXT_CLR, fontsize=9, fontweight='bold')

    ax2 = ax1.twinx()
    ax2.plot(pcs, cumr * 100, 'o-', color=PALETTE[2], linewidth=2.2,
             markersize=8, markerfacecolor='white', label='Cumulative (%)')
    ax2.axhline(80, color=PALETTE[3], linestyle='--', linewidth=1.2, alpha=0.7)
    ax2.text(len(pcs) - 0.5, 81, '80%', color=PALETTE[3], fontsize=8)
    ax2.set_ylim(0, 110)
    ax2.set_ylabel('Cumulative Explained Variance (%)', color=TEXT_CLR)
    ax2.tick_params(colors=TEXT_CLR)

    ax1.set_xlabel('Principal Component', color=TEXT_CLR)
    ax1.set_ylabel('Explained Variance (%)', color=TEXT_CLR)
    ax1.set_title('Scree Plot – Explained Variance Ratio theo từng PC',
                  color=TEXT_CLR, fontsize=13, fontweight='bold')

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               facecolor=BG_PANEL, labelcolor=TEXT_CLR, fontsize=9,
               framealpha=0.6, loc='center right')

    _save(fig, os.path.join(output_dir, 'viz8_scree_plot.png'))
    return pca, X_scaled, rfm[feats].dropna().index


# ══════════════════════════════════════════════════════════
# VIZ-9  PCA Scatter 2D – PC1 vs PC2 tô màu theo phân khúc
# ══════════════════════════════════════════════════════════
def plot_pca_2d(rfm_seg, output_dir='.'):
    """
    Scatter 2D: phân bố khách hàng trên PC1-PC2, tô màu theo SegmentName.
    """

    print("\n📊 [VIZ-9] PCA Scatter 2D...")

    feats = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'PurchaseFrequency']
    df = rfm_seg[feats + ['SegmentName']].dropna().copy()
    df['LogMonetary']  = np.log1p(df['Monetary'])
    df['LogFrequency'] = np.log1p(df['Frequency'])
    final = ['Recency', 'LogFrequency', 'LogMonetary', 'AvgOrderValue', 'PurchaseFrequency']
    X_scaled = StandardScaler().fit_transform(df[final].values)

    pca   = PCA(n_components=2)
    comps = pca.fit_transform(X_scaled)
    df['PC1'] = comps[:, 0]
    df['PC2'] = comps[:, 1]

    segs      = df['SegmentName'].unique()
    seg_color = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(segs)}

    fig, ax = plt.subplots(figsize=(10, 7), facecolor=BG_DARK)
    _apply_dark_style(fig, [ax])

    for seg in segs:
        sub = df[df['SegmentName'] == seg]
        ax.scatter(sub['PC1'], sub['PC2'],
                   c=seg_color[seg], s=14, alpha=0.45, label=seg, edgecolors='none')

    # Centroid labels
    for seg in segs:
        sub = df[df['SegmentName'] == seg]
        cx, cy = sub['PC1'].mean(), sub['PC2'].mean()
        ax.scatter(cx, cy, c=seg_color[seg], s=180, marker='*',
                   edgecolors='white', linewidths=0.8, zorder=5)
        ax.text(cx, cy + 0.15, seg, color=seg_color[seg],
                fontsize=8, ha='center', fontweight='bold')

    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f'PC1 ({ev[0]*100:.1f}% variance)', color=TEXT_CLR, fontsize=10)
    ax.set_ylabel(f'PC2 ({ev[1]*100:.1f}% variance)', color=TEXT_CLR, fontsize=10)
    ax.set_title('PCA Scatter 2D – Phân bố khách hàng theo PC1 & PC2',
                 color=TEXT_CLR, fontsize=13, fontweight='bold')
    ax.legend(facecolor=BG_PANEL, labelcolor=TEXT_CLR, fontsize=8,
              framealpha=0.6, markerscale=2)

    _save(fig, os.path.join(output_dir, 'viz9_pca_2d.png'))


# ══════════════════════════════════════════════════════════
# VIZ-10  PCA Scatter 3D – PC1-PC2-PC3
# ══════════════════════════════════════════════════════════
def plot_pca_3d(rfm_seg, output_dir='.'):
    """
    Scatter 3D: phân bố khách hàng trên PC1-PC2-PC3, tô màu theo SegmentName.
    Lưu 2 góc nhìn (azim=30 và azim=120) để dùng trong báo cáo.
    """

    print("\n📊 [VIZ-10] PCA Scatter 3D...")

    feats = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'PurchaseFrequency']
    df = rfm_seg[feats + ['SegmentName']].dropna().copy()
    df['LogMonetary']  = np.log1p(df['Monetary'])
    df['LogFrequency'] = np.log1p(df['Frequency'])
    final = ['Recency', 'LogFrequency', 'LogMonetary', 'AvgOrderValue', 'PurchaseFrequency']
    X_scaled = StandardScaler().fit_transform(df[final].values)

    pca   = PCA(n_components=3)
    comps = pca.fit_transform(X_scaled)
    df['PC1'] = comps[:, 0]
    df['PC2'] = comps[:, 1]
    df['PC3'] = comps[:, 2]

    segs      = df['SegmentName'].unique()
    seg_color = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(segs)}
    ev        = pca.explained_variance_ratio_

    for angle_idx, azim in enumerate([30, 120]):
        fig = plt.figure(figsize=(11, 8), facecolor=BG_DARK)
        ax  = fig.add_subplot(111, projection='3d')
        ax.set_facecolor(BG_PANEL)
        fig.patch.set_facecolor(BG_DARK)

        # Sample để tránh quá đông điểm
        sample_df = df.sample(min(2000, len(df)), random_state=42)

        for seg in segs:
            sub = sample_df[sample_df['SegmentName'] == seg]
            ax.scatter(sub['PC1'], sub['PC2'], sub['PC3'],
                       c=seg_color[seg], s=10, alpha=0.4,
                       label=seg, edgecolors='none', depthshade=True)

        ax.set_xlabel(f'PC1 ({ev[0]*100:.1f}%)', color=TEXT_CLR, fontsize=9, labelpad=8)
        ax.set_ylabel(f'PC2 ({ev[1]*100:.1f}%)', color=TEXT_CLR, fontsize=9, labelpad=8)
        ax.set_zlabel(f'PC3 ({ev[2]*100:.1f}%)', color=TEXT_CLR, fontsize=9, labelpad=8)
        ax.tick_params(colors=TEXT_CLR, labelsize=7)
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor(GRID_CLR)
        ax.yaxis.pane.set_edgecolor(GRID_CLR)
        ax.zaxis.pane.set_edgecolor(GRID_CLR)
        ax.view_init(elev=20, azim=azim)

        ax.set_title(f'PCA Scatter 3D – PC1/PC2/PC3  (azim={azim}°)\n'
                     f'Tổng variance: {sum(ev[:3])*100:.1f}%',
                     color=TEXT_CLR, fontsize=12, fontweight='bold', pad=12)
        ax.legend(facecolor=BG_PANEL, labelcolor=TEXT_CLR, fontsize=8,
                  framealpha=0.5, markerscale=2, loc='upper left')

        out = os.path.join(output_dir, f'viz10_pca_3d_azim{azim}.png')
        fig.savefig(out, dpi=150, bbox_inches='tight', facecolor=BG_DARK)
        plt.close(fig)
        print(f"   💾 Đã lưu: {out}")


# ══════════════════════════════════════════════════════════
# VIZ-11  Radar Chart – so sánh 5 chỉ số RFM+ giữa phân khúc
# ══════════════════════════════════════════════════════════
def plot_radar_chart(rfm_seg, output_dir='.'):
    """
    Radar chart so sánh 5 chỉ số RFM+ (chuẩn hóa MinMax 0-1) giữa các phân khúc.
    Recency được đảo nghịch (1 - norm) để "càng cao = càng tốt" cho mọi trục.
    """

    print("\n📊 [VIZ-11] Radar Chart so sánh phân khúc...")

    feats       = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'PurchaseFrequency']
    feat_labels = ['Recency\n(đảo)', 'Frequency', 'Monetary', 'AOV', 'Purchase\nFreq']

    # Tính mean của từng phân khúc
    profile = rfm_seg.groupby('SegmentName')[feats].mean()

    # MinMax scale 0→1 theo từng cột
    scaler  = MinMaxScaler()
    scaled  = pd.DataFrame(scaler.fit_transform(profile),
                           columns=feats, index=profile.index)
    # Đảo Recency: thấp = mua gần = tốt → đảo để radar "cao = tốt"
    scaled['Recency'] = 1 - scaled['Recency']

    segs = scaled.index.tolist()
    N    = len(feats)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # đóng vòng

    fig, ax = plt.subplots(figsize=(9, 8),
                           subplot_kw=dict(polar=True),
                           facecolor=BG_DARK)
    ax.set_facecolor(BG_PANEL)
    ax.spines['polar'].set_color(GRID_CLR)
    ax.grid(color=GRID_CLR, linestyle='--', linewidth=0.6, alpha=0.7)

    for i, seg in enumerate(segs):
        vals  = scaled.loc[seg].tolist()
        vals += vals[:1]
        color = PALETTE[i % len(PALETTE)]
        ax.plot(angles, vals, color=color, linewidth=2.2, label=seg)
        ax.fill(angles, vals, color=color, alpha=0.10)
        # Đánh dấu từng điểm
        ax.scatter(angles[:-1], vals[:-1], color=color, s=50, zorder=5)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(feat_labels, color=TEXT_CLR, fontsize=10)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'],
                       color=TEXT_CLR, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_title('Radar Chart – So sánh 5 chỉ số RFM+\ngiữa các phân khúc (MinMax 0–1)',
                 color=TEXT_CLR, fontsize=13, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.15),
              facecolor=BG_PANEL, labelcolor=TEXT_CLR, fontsize=9, framealpha=0.6)

    fig.patch.set_facecolor(BG_DARK)
    _save(fig, os.path.join(output_dir, 'viz11_radar_chart.png'))


# ══════════════════════════════════════════════════════════
# VIZ-12  Heatmap đặc điểm từng phân khúc × chỉ số RFM+
# ══════════════════════════════════════════════════════════
def plot_segment_heatmap(rfm_seg, output_dir='.'):
    """
    Heatmap: segment × feature, giá trị mean đã MinMaxScale 0-1.
    Hiển thị cả giá trị gốc trong ô để dễ đọc.
    """

    print("\n📊 [VIZ-12] Heatmap đặc điểm phân khúc...")

    feats = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'PurchaseFrequency']
    profile_raw    = rfm_seg.groupby('SegmentName')[feats].mean().round(1)
    scaler         = MinMaxScaler()
    profile_scaled = pd.DataFrame(
        scaler.fit_transform(profile_raw),
        columns=feats, index=profile_raw.index
    )

    fig, ax = plt.subplots(figsize=(11, max(4, len(profile_raw) * 1.2 + 1)),
                           facecolor=BG_DARK)
    ax.set_facecolor(BG_PANEL)

    # Tạo annot từ giá trị gốc (dùng map thay applymap cho pandas >= 2.1)
    _fmt = lambda v: f'{v:,.0f}' if v >= 100 else f'{v:.1f}'
    try:
        annot = profile_raw.map(_fmt)          # pandas >= 2.1
    except AttributeError:
        annot = profile_raw.applymap(_fmt)     # pandas < 2.1

    sns.heatmap(profile_scaled, annot=annot, fmt='', cmap='YlOrRd',
                linewidths=1.0, linecolor=BG_DARK, ax=ax,
                annot_kws=dict(size=10, color='black', fontweight='bold'),
                cbar_kws=dict(shrink=0.7))

    ax.set_title('Heatmap đặc điểm phân khúc × chỉ số RFM+\n(màu = MinMax 0–1 | số = giá trị gốc)',
                 color=TEXT_CLR, fontsize=13, fontweight='bold', pad=14)
    ax.set_xlabel('Chỉ số RFM+', color=TEXT_CLR, fontsize=10)
    ax.set_ylabel('Phân khúc', color=TEXT_CLR, fontsize=10)
    ax.tick_params(colors=TEXT_CLR, labelsize=9)
    ax.set_xticklabels(feats, rotation=25, ha='right', color=TEXT_CLR)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, color=TEXT_CLR)

    cbar = ax.collections[0].colorbar
    cbar.ax.yaxis.set_tick_params(color=TEXT_CLR)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_CLR)
    fig.patch.set_facecolor(BG_DARK)

    _save(fig, os.path.join(output_dir, 'viz12_segment_heatmap.png'))


# ══════════════════════════════════════════════════════════
# VIZ-13  ANOVA F-statistic Bar Chart
# ══════════════════════════════════════════════════════════
def plot_anova_fstat(rfm_seg, output_dir='.'):
    """
    Tính ANOVA one-way cho mỗi feature RFM+ giữa các phân khúc.
    Vẽ bar chart F-statistic, thêm ngưỡng p<0.05 và annotate p-value.
    """
    print("\n📊 [VIZ-13] ANOVA F-statistic Bar Chart...")

    feats = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'PurchaseFrequency']
    segs  = rfm_seg['SegmentName'].unique()

    f_stats, p_vals = [], []
    for feat in feats:
        groups = [rfm_seg.loc[rfm_seg['SegmentName'] == s, feat].dropna().values
                  for s in segs]
        groups = [g for g in groups if len(g) > 1]
        f, p   = stats.f_oneway(*groups)
        f_stats.append(f)
        p_vals.append(p)
        print(f"   {feat}: F={f:.2f}, p={p:.4e}")

    fig, ax = plt.subplots(figsize=(10, 5), facecolor=BG_DARK)
    _apply_dark_style(fig, [ax])

    colors = [PALETTE[2] if p < 0.05 else PALETTE[4] for p in p_vals]
    bars   = ax.barh(feats, f_stats, color=colors, edgecolor='none', height=0.55)

    for bar, f, p in zip(bars, f_stats, p_vals):
        sig  = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
        p_str = f'p={p:.2e}' if p >= 0.0001 else f'p<0.0001'
        ax.text(f + max(f_stats) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'F={f:.1f}  {sig}  ({p_str})',
                va='center', color=TEXT_CLR, fontsize=8.5)

    ax.set_xlabel('F-statistic (ANOVA one-way)', color=TEXT_CLR, fontsize=10)
    ax.set_title('ANOVA F-statistic – Khả năng phân biệt phân khúc\ntheo từng chỉ số RFM+',
                 color=TEXT_CLR, fontsize=13, fontweight='bold')
    ax.set_xlim(0, max(f_stats) * 1.45)
    ax.invert_yaxis()

    # Legend giải thích màu
    legend_els = [Patch(facecolor=PALETTE[2], label='p < 0.05 (có ý nghĩa)'),
                  Patch(facecolor=PALETTE[4], label='p ≥ 0.05 (không có ý nghĩa)')]
    ax.legend(handles=legend_els, facecolor=BG_PANEL, labelcolor=TEXT_CLR,
              fontsize=9, framealpha=0.6, loc='lower right')

    _save(fig, os.path.join(output_dir, 'viz13_anova_fstat.png'))


def _silhouette_manual(X, labels):
    """
    Tính Silhouette Score thủ công bằng numpy — tránh bug sklearn.
    Chỉ dùng tối đa 1500 điểm để giữ tốc độ.
    """
    rng = np.random.default_rng(0)
    n = len(X)
    if n > 1500:
        idx = rng.choice(n, 1500, replace=False)
        X, labels = X[idx], labels[idx]

    unique_labels = np.unique(labels)
    scores = []
    for i in range(len(X)):
        same   = X[labels == labels[i]]
        # a(i): khoảng cách TB trong cùng cụm (trừ bản thân)
        if len(same) > 1:
            a = np.mean(np.linalg.norm(same - X[i], axis=1))
        else:
            a = 0.0
        # b(i): khoảng cách TB nhỏ nhất sang cụm khác
        b_vals = []
        for lbl in unique_labels:
            if lbl == labels[i]:
                continue
            other = X[labels == lbl]
            b_vals.append(np.mean(np.linalg.norm(other - X[i], axis=1)))
        b = min(b_vals) if b_vals else 0.0
        scores.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(scores))



def plot_elbow_silhouette(rfm, k_range=range(2, 9), output_dir='.'):
    """
    Vẽ Elbow Curve (Inertia vs K) và Silhouette Score vs K
    để hỗ trợ chọn K tối ưu.
    """
    print("\n📊 [VIZ-7] Elbow Curve & Silhouette Score...")

    feats = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'PurchaseFrequency']
    X = rfm[feats].dropna().copy()
    X['LogMonetary']  = np.log1p(X['Monetary'])
    X['LogFrequency'] = np.log1p(X['Frequency'])
    final_feats = ['Recency', 'LogFrequency', 'LogMonetary', 'AvgOrderValue', 'PurchaseFrequency']
    # Chuyển sang numpy array để tránh lỗi với sklearn mới
    X_scaled = StandardScaler().fit_transform(X[final_feats].values)

    inertias, sil_scores = [], []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels_full = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        score = _silhouette_manual(X_scaled, labels_full)   # tự tính, không dùng sklearn
        sil_scores.append(score)
        print(f"   K={k}: inertia={km.inertia_:.0f}, silhouette={score:.4f}")

    k_list = list(k_range)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor=BG_DARK)
    _apply_dark_style(fig, [ax1, ax2])

    # ── Elbow ──
    ax1.plot(k_list, inertias, 'o-', color=PALETTE[0], linewidth=2.5,
             markersize=8, markerfacecolor='white')
    ax1.fill_between(k_list, inertias, alpha=0.1, color=PALETTE[0])
    ax1.set_xlabel('Số cụm K', color=TEXT_CLR)
    ax1.set_ylabel('Inertia (WCSS)', color=TEXT_CLR)
    ax1.set_title('Elbow Curve – Inertia vs K', color=TEXT_CLR,
                  fontweight='bold', fontsize=12)
    ax1.set_xticks(k_list)
    # Đánh dấu điểm gãy gần đúng
    best_k_elbow = k_list[np.argmax(np.diff(np.diff(inertias))) + 1]
    ax1.axvline(best_k_elbow, color=PALETTE[2], linestyle='--', linewidth=1.5,
                label=f'Elbow ≈ K={best_k_elbow}')
    ax1.legend(labelcolor=TEXT_CLR, fontsize=9, framealpha=0.3)

    # ── Silhouette ──
    bars = ax2.bar(k_list, sil_scores, color=PALETTE[1], alpha=0.8,
                   edgecolor='none', width=0.6)
    best_sil_k = k_list[np.argmax(sil_scores)]
    bars[best_sil_k - k_list[0]].set_color(PALETTE[2])
    ax2.plot(k_list, sil_scores, 'o-', color='white', linewidth=1.5,
             markersize=6)
    for i, (k, s) in enumerate(zip(k_list, sil_scores)):
        ax2.text(k, s + 0.003, f'{s:.3f}', ha='center',
                 color=TEXT_CLR, fontsize=8)
    ax2.set_xlabel('Số cụm K', color=TEXT_CLR)
    ax2.set_ylabel('Silhouette Score', color=TEXT_CLR)
    ax2.set_title('Silhouette Score vs K\n(cao hơn = tốt hơn)',
                  color=TEXT_CLR, fontweight='bold', fontsize=12)
    ax2.set_xticks(k_list)
    ax2.axvline(best_sil_k, color=PALETTE[2], linestyle='--', linewidth=1.5,
                label=f'Best K={best_sil_k}')
    ax2.legend(labelcolor=TEXT_CLR, fontsize=9, framealpha=0.3)

    fig.suptitle('Lựa chọn K tối ưu – Elbow & Silhouette',
                 color=TEXT_CLR, fontsize=13, fontweight='bold')

    _save(fig, os.path.join(output_dir, 'viz7_elbow_silhouette.png'))

    return best_sil_k


# -------------------------------
# 2. Xây dựng chỉ số RFM + Chi tiêu nâng cao
# -------------------------------
def calculate_rfm_plus(df, snapshot_date=None):
    """
    Tính các chỉ số RFM và xử lý missing values
    """
    if snapshot_date is None:
        snapshot_date = df['InvoiceDate'].max() + timedelta(days=1)
    
    print(f"Ngày snapshot: {snapshot_date}")
    
    # RFM cơ bản
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
        'InvoiceNo': 'nunique',
        'TotalAmount': 'sum',
        'Quantity': 'sum',
        'StockCode': 'nunique'
    }).rename(columns={
        'InvoiceDate': 'Recency',
        'InvoiceNo': 'Frequency',
        'TotalAmount': 'Monetary',
        'Quantity': 'TotalQuantity',
        'StockCode': 'UniqueProducts'
    })
    
    # Giá trị đơn hàng trung bình
    rfm['AvgOrderValue'] = rfm['Monetary'] / rfm['Frequency']
    
    # Tính tần suất mua hàng (ngày giữa các lần mua)
    purchase_dates = df.groupby('CustomerID')['InvoiceDate'].apply(
        lambda x: sorted(x.dt.date.unique())
    )
    
    avg_purchase_interval = []
    for cust_id, dates in purchase_dates.items():
        if len(dates) > 1:
            intervals = [(dates[i+1] - dates[i]).days for i in range(len(dates)-1)]
            avg_purchase_interval.append(np.mean(intervals))
        else:
            avg_purchase_interval.append(np.nan)
    
    rfm['PurchaseFrequency'] = avg_purchase_interval
    
    # Xử lý NaN cho TẤT CẢ các cột
    print("\n🔍 Xử lý dữ liệu khuyết (NaN):")
    for col in ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'PurchaseFrequency']:
        if rfm[col].isnull().any():
            before = rfm[col].isnull().sum()
            median_val = rfm[col].median()
            rfm[col].fillna(median_val, inplace=True)
            print(f"   Cột {col}: đã điền {before} giá trị NaN bằng median = {median_val:.2f}")
    
    print(f"Số lượng khách hàng sau khi tính RFM: {len(rfm)}")
    
    return rfm
# -------------------------------
# 3. Phân cụm khách hàng
# -------------------------------
# -------------------------------
# 3. Phân cụm khách hàng (ĐÃ SỬA LỖI NaN)
# -------------------------------
def segment_customers(rfm_df, n_clusters=4):
    """
    Phân cụm dựa trên hành vi chi tiêu & tần suất
    ĐÃ THÊM XỬ LÝ NaN
    """
    features = ['Recency', 'Frequency', 'Monetary', 'AvgOrderValue', 'PurchaseFrequency']
    df_feat = rfm_df[features].copy()
    
    # *** KIỂM TRA VÀ XỬ LÝ NaN ***
    print("\n🔍 Kiểm tra dữ liệu bị khuyết (NaN):")
    print(df_feat.isnull().sum())
    
    # Xóa các dòng có NaN (nếu ít)
    before_len = len(df_feat)
    df_feat = df_feat.dropna()
    after_len = len(df_feat)
    
    if before_len > after_len:
        print(f"⚠️ Đã xóa {before_len - after_len} dòng có dữ liệu khuyết")
        # Cập nhật lại rfm_df để đồng bộ
        rfm_df = rfm_df.loc[df_feat.index]
    
    # Log transform cho Monetary và Frequency vì phân phối lệch
    df_feat['LogMonetary'] = np.log1p(df_feat['Monetary'])
    df_feat['LogFrequency'] = np.log1p(df_feat['Frequency'])
    
    # Chọn cột cuối cùng để scale
    final_features = ['Recency', 'LogFrequency', 'LogMonetary', 'AvgOrderValue', 'PurchaseFrequency']
    X = df_feat[final_features]
    
    # *** KIỂM TRA LẦN CUỐI TRƯỚC KHI SCALE ***
    if X.isnull().any().any():
        print("⚠️ Vẫn còn NaN trong dữ liệu! Đang xử lý...")
        # Điền giá trị trung bình cho các cột số
        for col in X.columns:
            if X[col].isnull().any():
                median_val = X[col].median()
                X[col].fillna(median_val, inplace=True)
                print(f"   Đã điền median cho cột {col}: {median_val:.2f}")
    
    # Chuẩn hóa
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Phân cụm KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    # Gán nhãn cluster cho rfm_df (đồng bộ index)
    rfm_df['Segment'] = cluster_labels
    
    # Lưu thông tin cluster centers để phân tích
    cluster_centers = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=final_features
    )
    
    print(f"\n✅ Đã phân cụm thành công {len(rfm_df)} khách hàng vào {n_clusters} nhóm")
    
    return rfm_df, kmeans, scaler, final_features, cluster_centers
# -------------------------------
# 4. Đặt tên phân khúc dựa trên hành vi
# -------------------------------
def name_segments(rfm_df):
    segment_profiles = rfm_df.groupby('Segment').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean',
        'AvgOrderValue': 'mean',
        'PurchaseFrequency': 'mean'
    }).round(2)
    
    print("\nPhân tích đặc điểm từng phân khúc:")
    print(segment_profiles)
    
    # Đặt tên thông minh dựa trên chỉ số
    names = {}
    for seg in segment_profiles.index:
        r = segment_profiles.loc[seg, 'Recency']
        f = segment_profiles.loc[seg, 'Frequency']
        m = segment_profiles.loc[seg, 'Monetary']
        pf = segment_profiles.loc[seg, 'PurchaseFrequency']
        
        if r < 30 and f > 5 and m > 1000:
            names[seg] = 'VIP - Chi tiêu cao, mua thường xuyên'
        elif r < 60 and m > 500:
            names[seg] = 'Trung thành - Giá trị cao'
        elif r > 180:
            names[seg] = 'Rời đi - Không mua lâu'
        elif f <= 2:
            names[seg] = 'Mua thử - Tần suất thấp'
        elif pf < 30:  # Mua cách nhau dưới 30 ngày
            names[seg] = 'Mua sắm thường xuyên'
        elif m < 100:
            names[seg] = 'Chi tiêu thấp - Tiềm năng'
        else:
            names[seg] = f'Khách hàng phổ thông'
    
    rfm_df['SegmentName'] = rfm_df['Segment'].map(names)
    return rfm_df

# -------------------------------
# 5. Hàm chính chạy pipeline
# -------------------------------
def run_pipeline(filepath, n_clusters=4, output_dir='.', run_viz=False):
    """
    Chạy toàn bộ pipeline phân tích khách hàng.

    Parameters
    ----------
    filepath    : đường dẫn file CSV
    n_clusters  : số cụm K-Means
    output_dir  : thư mục lưu biểu đồ (mặc định: thư mục hiện tại)
    run_viz     : True → sinh toàn bộ biểu đồ, False → bỏ qua (dùng khi gọi từ dashboard)
    """
    print("="*50)
    print("BẮT ĐẦU PIPELINE PHÂN TÍCH KHÁCH HÀNG")
    print("="*50)

    os.makedirs(output_dir, exist_ok=True)

    print("\n1. Đang tải và làm sạch dữ liệu...")
    df_raw, df_original = load_and_clean_data(filepath)

    if run_viz:
        plot_missing_values(df_original, output_dir)   # dùng bản GỐC chưa làm sạch

    print("\n2. Tính chỉ số RFM+...")
    rfm = calculate_rfm_plus(df_raw)

    if run_viz:
        plot_distribution_before_after_log(rfm, output_dir)
        plot_normalized_boxplot(rfm, output_dir)
        plot_correlation_heatmap(rfm, output_dir)
        plot_elbow_silhouette(rfm, k_range=range(2, 9), output_dir=output_dir)

    print("\n3. Phân cụm khách hàng...")
    rfm_seg, model, scaler, features, centers = segment_customers(rfm, n_clusters)

    print("\n4. Đặt tên phân khúc...")
    rfm_seg = name_segments(rfm_seg)

    if run_viz:
        plot_segment_distribution(rfm_seg, output_dir)
        plot_scatter_matrix(rfm_seg, output_dir)
        # ── VIZ mới ──
        plot_scree(rfm, output_dir)
        plot_pca_2d(rfm_seg, output_dir)
        plot_pca_3d(rfm_seg, output_dir)
        plot_radar_chart(rfm_seg, output_dir)
        plot_segment_heatmap(rfm_seg, output_dir)
        plot_anova_fstat(rfm_seg, output_dir)

    print("\n5. Thống kê phân bố khách hàng:")
    print(rfm_seg['SegmentName'].value_counts())

    print("\n" + "="*50)
    print("PIPELINE HOÀN TẤT!")
    if run_viz:
        print(f"📁 Biểu đồ đã lưu tại: {os.path.abspath(output_dir)}")
    print("="*50)

    return rfm_seg, df_raw, model, scaler, features
# -------------------------------
# 6. Phần chạy thử (chỉ chạy khi file được thực thi trực tiếp)
# -------------------------------
if __name__ == "__main__":
    import sys

    print("\n🔍 TÌM ĐƯỜNG DẪN FILE DỮ LIỆU...")

    # Script nằm ở src/, data nằm ở ../data/ hoặc data/ hoặc cùng thư mục
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # ── 1. Danh sách đường dẫn ưu tiên để thử ──
    possible_paths = [
        os.path.join(script_dir, "../data/archive/data.csv"),
        os.path.join(script_dir, "../data/data.csv"),
        os.path.join(script_dir, "data/archive/data.csv"),
        os.path.join(script_dir, "data/data.csv"),
        os.path.join(script_dir, "data.csv"),
    ]

    file_found = None
    for path in possible_paths:
        norm = os.path.normpath(path)
        if os.path.isfile(norm):          # phải là FILE, không phải thư mục
            file_found = norm
            print(f"✅ Tìm thấy file tại: {file_found}")
            break

    # ── 2. Tự động quét tìm file CSV nếu chưa tìm thấy ──
    if file_found is None:
        print("⚠️  Không tìm thấy file theo đường dẫn mặc định.")
        print("🔎 Đang tự động quét tìm file .csv trong dự án...\n")

        search_roots = [
            script_dir,
            os.path.join(script_dir, ".."),
            os.path.join(script_dir, "../data"),
        ]
        csv_candidates = []
        for root in search_roots:
            root = os.path.normpath(root)
            if os.path.isdir(root):
                for dirpath, _, filenames in os.walk(root):
                    for fname in filenames:
                        if fname.lower().endswith(".csv"):
                            csv_candidates.append(os.path.normpath(
                                os.path.join(dirpath, fname)))

        if csv_candidates:
            print("📄 Các file CSV tìm thấy:")
            for i, p in enumerate(csv_candidates):
                print(f"   [{i}] {p}")
            choice = input("\n👉 Nhập số thứ tự hoặc nhập thẳng đường dẫn: ").strip()
            if choice.isdigit() and int(choice) < len(csv_candidates):
                file_found = csv_candidates[int(choice)]
            else:
                file_found = os.path.normpath(choice)
        else:
            file_found = input("\n👉 Không tìm thấy file CSV nào. "
                               "Vui lòng nhập đường dẫn đầy đủ: ").strip()

    # ── 3. Kiểm tra lần cuối ──
    if not os.path.isfile(file_found):
        print(f"❌ Vẫn không tìm thấy file tại: {file_found}")
        sys.exit(1)

    print(f"\n📂 Sẽ đọc file: {file_found}")

    # Thư mục lưu biểu đồ — cạnh file script, thư mục output_charts/
    output_dir = os.path.join(script_dir, 'output_charts')

    # Chạy pipeline (run_viz=True → sinh tất cả 7 biểu đồ)
    print("\n" + "="*50)
    result = run_pipeline(file_found, n_clusters=4,
                          output_dir=output_dir, run_viz=True)

    # Hiển thị kết quả
    rfm_seg, df_raw, model, scaler, features = result

    print("\n📊 KẾT QUẢ PHÂN KHÚC:")
    rfm_display = rfm_seg.reset_index()  # đưa CustomerID từ index → column

    print("\n10 khách hàng đầu tiên:")
    print(rfm_display[['CustomerID', 'SegmentName', 'Monetary', 'Frequency', 'Recency']].head(10))

    print("\n📈 Thống kê theo phân khúc:")
    summary = rfm_display.groupby('SegmentName').agg({
        'CustomerID': 'count',
        'Monetary': ['mean', 'sum'],
        'Frequency': 'mean',
        'Recency': 'mean'
    }).round(2)
    print(summary)