# -*- coding: utf-8 -*-
"""
植被韧性分析 (Vegetation Resilience Analysis)
==============================================
基于 Critical Slowing Down 理论，计算 AC1 和 Variance 代理指标
数据源：PKU GIMMS NDVI V1.2 (1982-2022)

两种去趋势方法：
  方法 A — 月气候态 + 线性去趋势
  方法 B — STL 分解

使用方法：修改下方 METHOD 变量，然后 python ndvi_resilience.py
  METHOD = "A"   → 先跑，选定典型像元坐标
  METHOD = "B"   → 后跑，复用方法A的典型像元
"""

import os
import re
import glob
import time
import warnings
import numpy as np
import rasterio
from rasterio.mask import mask as rasterio_mask
from rasterio.features import rasterize as rasterio_rasterize
import geopandas as gpd
from shapely.geometry import mapping
from collections import OrderedDict
from scipy import stats
import pymannkendall as mk
from joblib import Parallel, delayed
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 配置区
# ============================================================
METHOD = "B"          # "A" = 月气候态+线性去趋势 / "B" = STL分解

# 路径
NDVI_DIRS = [
    r"G:\mapdata\NDVI\PKU_GIMMS_NDVI_AVHRR_MODIS_consolidated_1982_1990",
    r"G:\mapdata\NDVI\PKU_GIMMS_NDVI_AVHRR_MODIS_consolidated_1991_2000",
    r"G:\mapdata\NDVI\PKU_GIMMS_NDVI_AVHRR_MODIS_consolidated_2001_2010",
    r"G:\mapdata\NDVI\PKU_GIMMS_NDVI_AVHRR_MODIS_consolidated_2011_2022",
]
SHP_PATH = r"G:\mapdata\气候确定边界\克里金综合折算交错带S10.shp"
CACHE_CUBE_PATH = r"G:\mapdata\NDVI\韧性结果\monthly_ndvi_cube.npy"
CACHE_LABELS_PATH = r"G:\mapdata\NDVI\韧性结果\time_labels.npy"
RESULT_ROOT = r"G:\mapdata\NDVI\Resilience_Results"
TYPICAL_PIXELS_PATH = os.path.join(RESULT_ROOT, "typical_pixels.npy")

if METHOD == "A":
    OUT_DIR = os.path.join(RESULT_ROOT, "MA")
else:
    OUT_DIR = os.path.join(RESULT_ROOT, "STL")

MAP_DIR = os.path.join(OUT_DIR, "spatial_maps")
PIXEL_DIR = os.path.join(OUT_DIR, "pixel_plots")
os.makedirs(MAP_DIR, exist_ok=True)
os.makedirs(PIXEL_DIR, exist_ok=True)

# 核心参数 (遵循论文 CSD 框架)
WINDOW_SIZE = 60         # 滑动窗口 60 月 (5年)
WINDOW_STEP = 1          # 步长 1 月
DT = 1                   # Δt
NDVI_THRESHOLD = 0.1     # 最小 max NDVI
MIN_VALID_RATIO = 0.7    # 序列最小有效比例
N_JOBS = -1              # 并行核数
STL_PERIOD = 12          # STL 季节周期
N_SAMPLE_PIXELS = 5      # 典型像元数量
MK_ALPHA = 0.05          # MK 显著性水平
RATIO_THRESH = 2.0       # |r_var|/|r_ac1| 可靠性阈值
SPLIT_YEAR = 2001        # 分时段对比年份


# ============================================================
# 数据 IO
# ============================================================
def parse_date_from_filename(filename):
    m = re.search(r'(\d{4})(\d{2})(\d{2})\.tif$', os.path.basename(filename))
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return None


def collect_all_tif_files(ndvi_dirs):
    all_files = []
    for d in ndvi_dirs:
        files = glob.glob(os.path.join(d, "PKU_GIMMS_NDVI_V1.2_*.tif"))
        files = [f for f in files if f.endswith('.tif') and '.tif.' not in f]
        all_files.extend(files)
    pairs = [(f, d) for f in all_files if (d := parse_date_from_filename(f)) is not None]
    pairs.sort(key=lambda x: (x[1][0], x[1][1], x[1][2]))
    return pairs


def read_and_clip_ndvi(tif_path, shapes, ref_profile=None):
    with rasterio.open(tif_path) as src:
        out_image, out_transform = rasterio_mask(
            src, shapes, crop=True, nodata=65535, all_touched=True
        )
        out_image = out_image[0].astype(np.float32)
        out_image[out_image >= 65535] = np.nan
        out_image = out_image * 0.001
        if ref_profile is None:
            ref_profile = src.profile.copy()
            ref_profile.update({
                'height': out_image.shape[0],
                'width': out_image.shape[1],
                'transform': out_transform,
                'dtype': 'float32',
                'nodata': np.nan,
            })
    return out_image, ref_profile


def build_monthly_cube(file_dates, shapes):
    monthly_groups = OrderedDict()
    for fpath, (y, m, h) in file_dates:
        monthly_groups.setdefault((y, m), []).append(fpath)
    time_labels = list(monthly_groups.keys())
    n_months = len(time_labels)
    print(f"  共 {n_months} 个月需要处理")
    first_file = list(monthly_groups.values())[0][0]
    sample_img, ref_profile = read_and_clip_ndvi(first_file, shapes)
    rows, cols = sample_img.shape
    print(f"  裁剪后栅格: {rows} 行 × {cols} 列")
    cube = np.full((n_months, rows, cols), np.nan, dtype=np.float32)
    print("  正在读取并合成月均 NDVI ...")
    for i, (ym, file_list) in enumerate(monthly_groups.items()):
        if (i + 1) % 50 == 0 or i == 0:
            print(f"    第 {i+1}/{n_months} 月: {ym[0]}年{ym[1]}月")
        half_data = []
        for fpath in file_list:
            try:
                img, _ = read_and_clip_ndvi(fpath, shapes, ref_profile)
                half_data.append(img)
            except Exception as e:
                print(f"    [警告] {os.path.basename(fpath)}: {e}")
        if half_data:
            cube[i] = np.nanmean(np.stack(half_data, axis=0), axis=0)
    return cube, time_labels, ref_profile


def create_geometry_mask(gdf, ref_profile):
    """根据 SHP 几何创建精确的像元遮罩 (1=区域内, 0=区域外)"""
    height = ref_profile['height']
    width = ref_profile['width']
    transform = ref_profile['transform']
    mask = rasterio_rasterize(
        [(geom, 1) for geom in gdf.geometry],
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype='uint8',
        all_touched=True
    )
    return mask.astype(bool)


# ============================================================
# 去趋势
# ============================================================
def detrend_climatology_linear(ts, period=12):
    """方法A: 月气候态移除 + 线性去趋势"""
    n = len(ts)
    valid = ~np.isnan(ts)
    if valid.sum() < period * 2:
        return np.full(n, np.nan)
    ts_filled = ts.copy()
    if (~valid).any():
        indices = np.arange(n)
        ts_filled = np.interp(indices, indices[valid], ts[valid])
    months = np.arange(n) % period
    clim = np.array([np.nanmean(ts_filled[months == m]) for m in range(period)])
    anomaly = ts_filled - clim[months]
    t = np.arange(n)
    valid2 = ~np.isnan(anomaly)
    if valid2.sum() < 4:
        return anomaly
    slope, intercept = np.polyfit(t[valid2], anomaly[valid2], 1)
    residual = anomaly - (slope * t + intercept)
    residual[~valid] = np.nan
    return residual


def detrend_stl(ts, period=12):
    """方法B: STL 分解取残差"""
    from statsmodels.tsa.seasonal import STL
    n = len(ts)
    valid = ~np.isnan(ts)
    if valid.sum() < 2 * period:
        return np.full(n, np.nan)
    ts_filled = ts.copy()
    if (~valid).any():
        indices = np.arange(n)
        ts_filled = np.interp(indices, indices[valid], ts[valid])
    try:
        residual = STL(ts_filled, period=period, robust=True).fit().resid
        residual[~valid] = np.nan
        return residual
    except Exception:
        return np.full(n, np.nan)


# ============================================================
# EWS 指标计算 (论文公式 1-5)
# ============================================================
def calc_ac1(window):
    """公式(1): lag-1 自相关系数"""
    x = window
    N = len(x)
    if N < 10:
        return np.nan
    x_mean = np.nanmean(x)
    dev = x - x_mean
    num = np.nansum(dev[:-1] * dev[1:])
    d1 = np.nansum(dev ** 2)
    d2 = np.nansum(dev[1:] ** 2)
    if d1 <= 0 or d2 <= 0:
        return np.nan
    return num / np.sqrt(d1 * d2)


def calc_variance(window):
    """公式(2): 方差"""
    if len(window) < 10:
        return np.nan
    return np.nanvar(window, ddof=1)


def calc_noise_sigma(window):
    """公式(5): σ 通过 Δx ~ x 线性回归的残差 RMSE 估计"""
    x = window
    if len(x) < 10:
        return np.nan
    dx = np.diff(x)
    x_lag = x[:-1]
    valid = ~(np.isnan(dx) | np.isnan(x_lag))
    if valid.sum() < 5:
        return np.nan
    try:
        slope, _, _, _, _ = stats.linregress(x_lag[valid], dx[valid])
    except Exception:
        return np.nan
    residuals = dx - slope * x_lag
    residuals = residuals[~np.isnan(residuals)]
    if len(residuals) < 2:
        return np.nan
    return np.sqrt(np.mean(residuals ** 2))


def calc_r_ac1(ac1, dt=DT):
    """公式(3): r_ac1 = ln(AC1) / Δt"""
    if np.isnan(ac1) or ac1 <= 0 or ac1 >= 1:
        return np.nan
    return np.log(ac1) / dt


def calc_r_var(variance, sigma, dt=DT):
    """公式(4): r_var = ln(1 - σ²/Var) / (2Δt)"""
    if np.isnan(variance) or np.isnan(sigma) or variance <= 0:
        return np.nan
    ratio = sigma ** 2 / variance
    if ratio >= 1 or ratio <= 0:
        return -ratio / (2 * dt)
    return np.log(1 - ratio) / (2 * dt)


# ============================================================
# 单像元韧性计算
# ============================================================
def compute_pixel_resilience(ts, method=METHOD):
    """对单个像元完整计算韧性时间序列"""
    n = len(ts)
    if np.isnan(ts).all():
        return None
    if np.nanmax(ts) < NDVI_THRESHOLD:
        return None
    if np.sum(~np.isnan(ts)) / n < MIN_VALID_RATIO:
        return None

    if method == "A":
        residual = detrend_climatology_linear(ts)
    else:
        residual = detrend_stl(ts)

    if np.isnan(residual).all():
        return None

    n_windows = (n - WINDOW_SIZE) // WINDOW_STEP + 1
    if n_windows < 1:
        return None

    ac1_series = np.full(n_windows, np.nan)
    var_series = np.full(n_windows, np.nan)
    r_ac1_series = np.full(n_windows, np.nan)
    r_var_series = np.full(n_windows, np.nan)

    for w in range(n_windows):
        start = w * WINDOW_STEP
        end = start + WINDOW_SIZE
        window = residual[start:end]
        if np.sum(~np.isnan(window)) < WINDOW_SIZE * 0.8:
            continue
        ac1 = calc_ac1(window)
        var = calc_variance(window)
        sigma = calc_noise_sigma(window)
        ac1_series[w] = ac1
        var_series[w] = var
        r_ac1_series[w] = calc_r_ac1(ac1)
        r_var_series[w] = calc_r_var(var, sigma)

    return ac1_series, var_series, r_ac1_series, r_var_series


def _process_one_pixel(args):
    r, c, ts = args
    res = compute_pixel_resilience(ts)
    return r, c, res


# ============================================================
# Mann-Kendall 趋势检验
# ============================================================
def mann_kendall_test(series, alpha=MK_ALPHA):
    """MK 趋势检验, 返回 (trend_str, p_value, slope)"""
    valid = series[~np.isnan(series)]
    if len(valid) < 4:
        return 'no trend', 1.0, 0.0
    try:
        result = mk.original_test(valid)
        return result.trend, result.p, result.slope
    except Exception:
        return 'no trend', 1.0, 0.0


# ============================================================
# 可靠性分类
# ============================================================
def classify_trend(sign_ac1, p_ac1, slope_ac1, sign_var, p_var, slope_var, ratio):
    """
    综合趋势分类 (参考 Liu et al. 2024)
      -2: 高置信下降 (双显著增加)
      -1: 可能下降   (单显著增加, 不反向)
       0: 无趋势
       1: 可能上升   (单显著减少, 不反向)
       2: 高置信上升 (双显著减少)
    """
    ac1_inc = (p_ac1 < MK_ALPHA) and (slope_ac1 > 0)
    ac1_dec = (p_ac1 < MK_ALPHA) and (slope_ac1 < 0)
    var_inc = (p_var < MK_ALPHA) and (slope_var > 0)
    var_dec = (p_var < MK_ALPHA) and (slope_var < 0)

    if ac1_inc and var_inc:
        return -2
    if ac1_dec and var_dec:
        return 2
    if (ac1_inc and not var_dec) or (var_inc and not ac1_dec):
        return -1
    if (ac1_dec and not var_inc) or (var_dec and not ac1_inc):
        return 1
    return 0


# ============================================================
# 可视化
# ============================================================
def get_extent_from_profile(profile):
    t = profile['transform']
    w, h = profile['width'], profile['height']
    left, top = t * (0, 0)
    right, bottom = t * (w, h)
    return [left, right, bottom, top]


def plot_mean_resilience(r_ac1_mean, r_var_mean, extent, gdf, out_path):
    """① 平均韧性空间分布 (1×2)"""
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, data, title in zip(
        axes,
        [r_ac1_mean, r_var_mean],
        [r'平均韧性 $\lambda_{AC1}$', r'平均韧性 $\lambda_{Var}$']
    ):
        valid = data[~np.isnan(data)]
        if len(valid) > 0:
            vmin, vmax = np.percentile(valid, [2, 98])
        else:
            vmin, vmax = -1, 0
        masked = np.ma.masked_invalid(data)
        im = ax.imshow(masked, extent=extent, cmap='RdYlGn_r',
                       vmin=vmin, vmax=vmax, aspect='auto')
        gdf.boundary.plot(ax=ax, color='black', linewidth=0.6)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel('经度', fontsize=11)
        ax.set_ylabel('纬度', fontsize=11)
        plt.colorbar(im, ax=ax, shrink=0.7)
    method_label = '月气候态+线性去趋势' if METHOD == 'A' else 'STL分解'
    plt.suptitle(f'北方农牧交错带 NDVI 植被韧性空间分布 ({method_label})',
                 fontsize=16, y=0.95)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [OK] {os.path.basename(out_path)}")


def plot_trend(slope_ac1, slope_var, p_ac1, trend_category, extent, gdf, out_path):
    """② MK 趋势综合图 (2×2)"""
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))

    # 左上: AC1 Sen's slope
    data = np.ma.masked_invalid(slope_ac1)
    v = np.nanpercentile(np.abs(slope_ac1[~np.isnan(slope_ac1)]), 95)
    im = axes[0, 0].imshow(data, extent=extent, cmap='RdBu_r',
                           vmin=-v, vmax=v, aspect='auto')
    gdf.boundary.plot(ax=axes[0, 0], color='black', linewidth=0.5)
    axes[0, 0].set_title(r"$\lambda_{AC1}$ Sen's slope", fontsize=13)
    plt.colorbar(im, ax=axes[0, 0], shrink=0.7)

    # 右上: Var Sen's slope
    data = np.ma.masked_invalid(slope_var)
    v = np.nanpercentile(np.abs(slope_var[~np.isnan(slope_var)]), 95)
    im = axes[0, 1].imshow(data, extent=extent, cmap='RdBu_r',
                           vmin=-v, vmax=v, aspect='auto')
    gdf.boundary.plot(ax=axes[0, 1], color='black', linewidth=0.5)
    axes[0, 1].set_title(r"$\lambda_{Var}$ Sen's slope", fontsize=13)
    plt.colorbar(im, ax=axes[0, 1], shrink=0.7)

    # 左下: AC1 p 值
    data = np.ma.masked_invalid(p_ac1)
    im = axes[1, 0].imshow(data, extent=extent, cmap='YlOrRd_r',
                           vmin=0, vmax=0.1, aspect='auto')
    gdf.boundary.plot(ax=axes[1, 0], color='black', linewidth=0.5)
    axes[1, 0].set_title(r"$\lambda_{AC1}$ p 值", fontsize=13)
    plt.colorbar(im, ax=axes[1, 0], shrink=0.7)

    # 右下: 综合趋势分类
    cmap_cat = mcolors.ListedColormap(
        ['#d73027', '#fc8d59', '#cccccc', '#91bfdb', '#4575b4'])
    bounds_cat = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    norm_cat = mcolors.BoundaryNorm(bounds_cat, cmap_cat.N)
    masked_cat = np.ma.masked_invalid(trend_category.astype(float))
    im = axes[1, 1].imshow(masked_cat, extent=extent, cmap=cmap_cat,
                           norm=norm_cat, aspect='auto')
    gdf.boundary.plot(ax=axes[1, 1], color='black', linewidth=0.5)
    axes[1, 1].set_title('综合韧性趋势分类', fontsize=13)
    cbar = plt.colorbar(im, ax=axes[1, 1], shrink=0.7,
                        ticks=[-2, -1, 0, 1, 2])
    cbar.ax.set_yticklabels(['高置信下降', '可能下降', '无趋势', '可能上升', '高置信上升'])

    method_label = '月气候态+线性去趋势' if METHOD == 'A' else 'STL分解'
    plt.suptitle(
        f'北方农牧交错带 NDVI 植被韧性趋势 Mann-Kendall 检验 ({method_label})',
        fontsize=16, y=0.95)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [OK] {os.path.basename(out_path)}")


def plot_reliability(reliab, extent, gdf, out_path):
    """③ 可靠性分类图 (1×1)"""
    cmap = mcolors.ListedColormap(
        ['#8B0000', '#FF8C00', '#D3D3D3', '#9ACD32', '#006400'])
    bounds = [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    fig, ax = plt.subplots(figsize=(10, 7))
    masked = np.ma.masked_invalid(reliab)
    im = ax.imshow(masked, extent=extent, cmap=cmap, norm=norm, aspect='auto')
    gdf.boundary.plot(ax=ax, color='black', linewidth=0.6)
    cbar = plt.colorbar(im, ax=ax, ticks=[-2, -1, 0, 1, 2], shrink=0.75)
    cbar.ax.set_yticklabels(
        ['反向(不可靠)', '倍数>2(不可靠)', '无趋势', '潜在趋势', '高置信度'])
    method_label = '月气候态+线性去趋势' if METHOD == 'A' else 'STL分解'
    ax.set_title(f'植被韧性趋势可靠性分类 ({method_label})', fontsize=13)
    ax.set_xlabel('经度', fontsize=11)
    ax.set_ylabel('纬度', fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [OK] {os.path.basename(out_path)}")


def plot_ratio(ratio, extent, gdf, out_path):
    """④ 倍数比率图 (1×1)"""
    fig, ax = plt.subplots(figsize=(10, 7))
    arr = np.clip(ratio, 0, 5)
    masked = np.ma.masked_invalid(arr)
    im = ax.imshow(masked, extent=extent, cmap='YlOrRd',
                   vmin=0, vmax=5, aspect='auto')
    gdf.boundary.plot(ax=ax, color='black', linewidth=0.6)
    plt.colorbar(im, ax=ax, shrink=0.75,
                 label=r'$|\lambda_{Var}| \;/\; |\lambda_{AC1}|$')
    ax.set_title(r'$|\lambda_{Var}| / |\lambda_{AC1}|$ 倍数图 (>2 为不可靠)', fontsize=13)
    ax.set_xlabel('经度', fontsize=11)
    ax.set_ylabel('纬度', fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [OK] {os.path.basename(out_path)}")


def plot_diff(diff_ac1, diff_var, extent, gdf, out_path):
    """⑤ 分时段差值图 (1×2)"""
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    for ax, data, title in zip(
        axes,
        [diff_ac1, diff_var],
        [r'$\Delta \lambda_{AC1}$ (后期 减 前期)',
         r'$\Delta \lambda_{Var}$ (后期 减 前期)']
    ):
        valid = data[~np.isnan(data)]
        if len(valid) > 0:
            vabs = np.percentile(np.abs(valid), 95)
        else:
            vabs = 0.01
        masked = np.ma.masked_invalid(data)
        im = ax.imshow(masked, extent=extent, cmap='RdBu_r',
                       vmin=-vabs, vmax=vabs, aspect='auto')
        gdf.boundary.plot(ax=ax, color='black', linewidth=0.6)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel('经度', fontsize=11)
        ax.set_ylabel('纬度', fontsize=11)
        plt.colorbar(im, ax=ax, shrink=0.7,
                     label='差值 (正值=韧性下降, 负值=韧性上升)')
    method_label = '月气候态+线性去趋势' if METHOD == 'A' else 'STL分解'
    plt.suptitle(
        f'北方农牧交错带 NDVI 植被韧性变化 ({method_label})\n'
        f'({SPLIT_YEAR}-2022 vs 1982-{SPLIT_YEAR - 1})',
        fontsize=16, y=0.95)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [OK] {os.path.basename(out_path)}")


def plot_pixel_diagnosis(window_years, ac1_ts, var_ts, r_ac1_ts, r_var_ts,
                         pixel_id, row, col, out_dir):
    """⑥⑦⑧ 典型像元三联诊断图"""
    color_ac1 = '#1f77b4'
    color_var = '#d62728'
    method_label = '月气候态+线性去趋势' if METHOD == 'A' else 'STL分解'
    method_short = 'MA' if METHOD == 'A' else 'STL'

    # Fig1: λ_AC1 与 λ_Var
    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax2 = ax1.twinx()
    ax1.plot(window_years, r_ac1_ts, color=color_ac1, linewidth=0.8,
             label=r'$\lambda_{AC1}$')
    ax2.plot(window_years, r_var_ts, color=color_var, linewidth=0.8,
             label=r'$\lambda_{Var}$')
    ax1.set_ylabel(r'$\lambda_{AC1}$ (resilience)', color=color_ac1, fontsize=12)
    ax2.set_ylabel(r'$\lambda_{Var}$ (resilience)', color=color_var, fontsize=12)
    ax1.tick_params(axis='y', labelcolor=color_ac1)
    ax2.tick_params(axis='y', labelcolor=color_var)
    ax1.set_xlabel('年份', fontsize=12)
    ax1.set_title(f'植被韧性时间序列 ({method_label})\n像元 ({row}, {col})',
                  fontsize=14)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'pixel_{pixel_id}_Fig1_lambda_{method_short}.png'),
                dpi=200, bbox_inches='tight')
    plt.close()

    # Fig2: AC1 与 λ_AC1
    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax2 = ax1.twinx()
    ax1.plot(window_years, ac1_ts, color=color_ac1, linewidth=0.8, label='AC1')
    ax2.plot(window_years, r_ac1_ts, color=color_var, linewidth=0.8,
             label=r'$\lambda_{AC1}$')
    ax1.set_ylabel('AC1', color=color_ac1, fontsize=12)
    ax2.set_ylabel(r'$\lambda_{AC1}$ (resilience)', color=color_var, fontsize=12)
    ax1.tick_params(axis='y', labelcolor=color_ac1)
    ax2.tick_params(axis='y', labelcolor=color_var)
    ax1.set_xlabel('年份', fontsize=12)
    ax1.set_title(f'AC1 与 λ_AC1 ({method_label})\n像元 ({row}, {col})', fontsize=14)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'pixel_{pixel_id}_Fig2_AC1_{method_short}.png'),
                dpi=200, bbox_inches='tight')
    plt.close()

    # Fig3: Variance 与 λ_Var
    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax2 = ax1.twinx()
    ax1.plot(window_years, var_ts, color=color_ac1, linewidth=0.8, label='Variance')
    ax2.plot(window_years, r_var_ts, color=color_var, linewidth=0.8,
             label=r'$\lambda_{Var}$')
    ax1.set_ylabel('Variance', color=color_ac1, fontsize=12)
    ax2.set_ylabel(r'$\lambda_{Var}$ (resilience)', color=color_var, fontsize=12)
    ax1.tick_params(axis='y', labelcolor=color_ac1)
    ax2.tick_params(axis='y', labelcolor=color_var)
    ax1.set_xlabel('年份', fontsize=12)
    ax1.set_title(f'Variance 与 λ_Var ({method_label})\n像元 ({row}, {col})', fontsize=14)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc='lower right', fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f'pixel_{pixel_id}_Fig3_Var_{method_short}.png'),
                dpi=200, bbox_inches='tight')
    plt.close()

    print(f"  [OK] 像元 {pixel_id} 三联图已保存")


# ============================================================
# 主流程
# ============================================================
def main():
    t0 = time.time()
    method_label = '月气候态+线性去趋势 (方法A)' if METHOD == 'A' else 'STL分解 (方法B)'
    print("=" * 60)
    print(f"  植被韧性分析 — {method_label}")
    print("=" * 60)

    # ---- Step 1: 读取 SHP ----
    print("\n[1/7] 读取 SHP 边界...")
    gdf = gpd.read_file(SHP_PATH)
    print(f"  CRS: {gdf.crs}  要素数: {len(gdf)}")
    shapes = [mapping(g) for g in gdf.geometry]

    # ---- Step 2: 收集 TIF ----
    print("\n[2/7] 收集 NDVI 文件...")
    file_dates = collect_all_tif_files(NDVI_DIRS)
    print(f"  共 {len(file_dates)} 个文件, "
          f"时间: {file_dates[0][1]} ~ {file_dates[-1][1]}")

    # ---- Step 3: 构建/加载月立方体 ----
    print("\n[3/7] 构建月 NDVI 数据立方体...")
    if os.path.exists(CACHE_CUBE_PATH) and os.path.exists(CACHE_LABELS_PATH):
        print("  发现缓存，直接加载...")
        monthly_cube = np.load(CACHE_CUBE_PATH)
        time_labels_arr = np.load(CACHE_LABELS_PATH)
        time_labels = [tuple(t) for t in time_labels_arr]
        first_file = file_dates[0][0]
        _, ref_profile = read_and_clip_ndvi(first_file, shapes)
    else:
        monthly_cube, time_labels, ref_profile = build_monthly_cube(
            file_dates, shapes)
        os.makedirs(os.path.dirname(CACHE_CUBE_PATH), exist_ok=True)
        np.save(CACHE_CUBE_PATH, monthly_cube)
        np.save(CACHE_LABELS_PATH, np.array(time_labels))
        print(f"  缓存已保存")

    n_months, rows, cols = monthly_cube.shape
    print(f"  立方体维度: {n_months} 月 × {rows} 行 × {cols} 列")

    # ---- 创建 SHP 几何遮罩 (精确裁剪到边界内) ----
    print("  创建 SHP 几何遮罩...")
    geom_mask = create_geometry_mask(gdf, ref_profile)
    print(f"  SHP 内像元数: {np.sum(geom_mask)} / {rows * cols}")

    # ---- Step 4: 像元筛选 + 韧性计算 ----
    print("\n[4/7] 逐像元计算韧性...")
    max_ndvi = np.nanmax(monthly_cube, axis=0)
    ndvi_mask = max_ndvi >= NDVI_THRESHOLD
    valid_mask = ndvi_mask & geom_mask
    valid_pixels = np.argwhere(valid_mask)
    n_valid = len(valid_pixels)
    n_outside = np.sum(ndvi_mask & ~geom_mask)
    print(f"  植被像元(NDVI≥0.1): {np.sum(ndvi_mask)}, "
          f"其中 SHP 外: {n_outside}")
    print(f"  最终有效像元(SHP内+植被): {n_valid} / {rows * cols}")

    tasks = [(r, c, monthly_cube[:, r, c].copy()) for r, c in valid_pixels]
    results = Parallel(n_jobs=N_JOBS, backend='loky', verbose=5)(
        delayed(_process_one_pixel)(t) for t in tasks
    )

    n_windows = (n_months - WINDOW_SIZE) // WINDOW_STEP + 1
    print(f"  滑动窗口数: {n_windows}")

    ac1_cube = np.full((n_windows, rows, cols), np.nan, dtype=np.float32)
    var_cube = np.full((n_windows, rows, cols), np.nan, dtype=np.float32)
    r_ac1_cube = np.full((n_windows, rows, cols), np.nan, dtype=np.float32)
    r_var_cube = np.full((n_windows, rows, cols), np.nan, dtype=np.float32)

    success = 0
    successful_pixels = []
    for r, c, res in results:
        if res is not None:
            ac1_s, var_s, rac_s, rvar_s = res
            ac1_cube[:, r, c] = ac1_s
            var_cube[:, r, c] = var_s
            r_ac1_cube[:, r, c] = rac_s
            r_var_cube[:, r, c] = rvar_s
            successful_pixels.append((r, c))
            success += 1
    print(f"  成功计算韧性: {success} / {n_valid}")

    # ---- 计算窗口中心年份 ----
    window_years = np.array([
        time_labels[int(w * WINDOW_STEP + WINDOW_SIZE // 2)][0]
        + (time_labels[int(w * WINDOW_STEP + WINDOW_SIZE // 2)][1] - 1) / 12.0
        if int(w * WINDOW_STEP + WINDOW_SIZE // 2) < len(time_labels)
        else np.nan
        for w in range(n_windows)
    ])

    # ---- Step 5: MK 检验 + 可靠性 ----
    print("\n[5/7] Mann-Kendall 趋势检验 + 可靠性分类...")
    p_ac1_map = np.full((rows, cols), np.nan, dtype=np.float32)
    slope_ac1_map = np.full((rows, cols), np.nan, dtype=np.float32)
    sign_ac1_map = np.zeros((rows, cols), dtype=np.int8)
    p_var_map = np.full((rows, cols), np.nan, dtype=np.float32)
    slope_var_map = np.full((rows, cols), np.nan, dtype=np.float32)
    sign_var_map = np.zeros((rows, cols), dtype=np.int8)
    trend_cat = np.full((rows, cols), np.nan, dtype=np.float32)

    # 平均韧性
    r_ac1_mean = np.nanmean(r_ac1_cube, axis=0)
    r_var_mean = np.nanmean(r_var_cube, axis=0)

    # 保存供统一色标使用
    np.save(os.path.join(RESULT_ROOT, f"{METHOD}_r_ac1_mean.npy"), r_ac1_mean)
    np.save(os.path.join(RESULT_ROOT, f"{METHOD}_r_var_mean.npy"), r_var_mean)
    print(f"  [OK] 平均韧性数组已保存: {METHOD}_r_ac1_mean.npy, {METHOD}_r_var_mean.npy")

    # 比率
    ratio_map = np.full((rows, cols), np.nan, dtype=np.float32)
    abs_a = np.abs(r_ac1_mean)
    abs_v = np.abs(r_var_mean)
    valid_both = (~np.isnan(r_ac1_mean)) & (~np.isnan(r_var_mean))
    with np.errstate(divide='ignore', invalid='ignore'):
        r_tmp = np.where((np.minimum(abs_a, abs_v) > 1e-12) & valid_both,
                         np.maximum(abs_a, abs_v) / np.minimum(abs_a, abs_v),
                         np.nan)
    ratio_map[valid_both] = r_tmp[valid_both]

    # 可靠性
    reliab = np.full((rows, cols), np.nan, dtype=np.float32)
    ratio_ok = (ratio_map <= RATIO_THRESH) & valid_both
    n_high_loss, n_pot_loss, n_no, n_pot_gain, n_high_gain = 0, 0, 0, 0, 0
    n_bad_ratio, n_bad_opp = 0, 0

    for r, c in tqdm(successful_pixels, desc="  MK检验"):
        trend_a, p_a, sl_a = mann_kendall_test(r_ac1_cube[:, r, c])
        trend_v, p_v, sl_v = mann_kendall_test(r_var_cube[:, r, c])
        p_ac1_map[r, c] = p_a
        slope_ac1_map[r, c] = sl_a
        p_var_map[r, c] = p_v
        slope_var_map[r, c] = sl_v

        if trend_a == 'increasing':
            sign_ac1_map[r, c] = 1
        elif trend_a == 'decreasing':
            sign_ac1_map[r, c] = -1
        if trend_v == 'increasing':
            sign_var_map[r, c] = 1
        elif trend_v == 'decreasing':
            sign_var_map[r, c] = -1

        cat = classify_trend(sign_ac1_map[r, c], p_a, sl_a,
                             sign_var_map[r, c], p_v, sl_v, ratio_map[r, c])
        trend_cat[r, c] = cat

        if cat == -2:
            n_high_loss += 1
        elif cat == -1:
            n_pot_loss += 1
        elif cat == 0:
            n_no += 1
        elif cat == 1:
            n_pot_gain += 1
        elif cat == 2:
            n_high_gain += 1

        # 可靠性分类
        same_sign = (sign_ac1_map[r, c] * sign_var_map[r, c]) > 0
        opp_sign = (sign_ac1_map[r, c] * sign_var_map[r, c]) < 0
        sig_a = p_a < MK_ALPHA
        sig_v = p_v < MK_ALPHA

        if not ratio_ok[r, c]:
            reliab[r, c] = -1
            n_bad_ratio += 1
        elif sig_a and sig_v and opp_sign:
            reliab[r, c] = -2
            n_bad_opp += 1
        elif sig_a and sig_v and same_sign:
            reliab[r, c] = 2
        elif (sig_a and not sig_v and sign_ac1_map[r, c] == sign_var_map[r, c]) or \
             (sig_v and not sig_a and sign_ac1_map[r, c] == sign_var_map[r, c]):
            reliab[r, c] = 1
        elif (sig_a and not sig_v and sign_var_map[r, c] == 0) or \
             (sig_v and not sig_a and sign_ac1_map[r, c] == 0):
            reliab[r, c] = 1
        elif not sig_a and not sig_v:
            reliab[r, c] = 0
        else:
            reliab[r, c] = 0

    # # ---- Step 6: 典型像元 ----
    # print("\n[6/7] 选取并绘制典型像元...")
    # if METHOD == "A":
    #     # 筛选无断层像元
    #     gap_free = []
    #     for r, c in successful_pixels:
    #         if not np.any(np.isnan(r_ac1_cube[:, r, c])):
    #             gap_free.append((r, c))
    #     print(f"  无断层像元: {len(gap_free)}")
    #     if len(gap_free) < N_SAMPLE_PIXELS:
    #         print(f"  放宽条件: 允许 NaN 比例 <5%")
    #         gap_free = []
    #         for r, c in successful_pixels:
    #             nan_ratio = np.sum(np.isnan(r_ac1_cube[:, r, c])) / n_windows
    #             if nan_ratio < 0.05:
    #                 gap_free.append((r, c))
    #         print(f"  放宽后: {len(gap_free)}")
    #     if len(gap_free) >= N_SAMPLE_PIXELS:
    #         indices = np.linspace(0, len(gap_free) - 1, N_SAMPLE_PIXELS, dtype=int)
    #         typical_pixels = [gap_free[i] for i in indices]
    #     else:
    #         typical_pixels = gap_free[:N_SAMPLE_PIXELS]
    #     # 写入文件供方法B复用
    #     os.makedirs(os.path.dirname(TYPICAL_PIXELS_PATH), exist_ok=True)
    #     np.save(TYPICAL_PIXELS_PATH, np.array(typical_pixels))
    #     print(f"  典型像元坐标已保存: {TYPICAL_PIXELS_PATH}")
    # else:
    #     if os.path.exists(TYPICAL_PIXELS_PATH):
    #         typical_pixels = [tuple(p) for p in np.load(TYPICAL_PIXELS_PATH)]
    #         print(f"  从方法A读取典型像元: {len(typical_pixels)} 个")
    #     else:
    #         print("  [警告] 未找到典型像元文件，请先运行 METHOD='A'")
    #         typical_pixels = []

    # for idx, (r, c) in enumerate(typical_pixels):
    #     plot_pixel_diagnosis(
    #         window_years,
    #         ac1_cube[:, r, c],
    #         var_cube[:, r, c],
    #         r_ac1_cube[:, r, c],
    #         r_var_cube[:, r, c],
    #         pixel_id=idx + 1,
    #         row=r, col=c,
    #         out_dir=PIXEL_DIR
    #     )

    # # ---- 分时段差值 ----
    # split_idx = None
    # for w in range(n_windows):
    #     center = int(w * WINDOW_STEP + WINDOW_SIZE // 2)
    #     if center < len(time_labels) and time_labels[center][0] >= SPLIT_YEAR:
    #         split_idx = w
    #         break
    # diff_ac1 = None
    # diff_var = None
    # if split_idx is not None and split_idx > 10:
    #     diff_ac1 = (np.nanmean(r_ac1_cube[split_idx:, :, :], axis=0) -
    #                 np.nanmean(r_ac1_cube[:split_idx, :, :], axis=0))
    #     diff_var = (np.nanmean(r_var_cube[split_idx:, :, :], axis=0) -
    #                 np.nanmean(r_var_cube[:split_idx, :, :], axis=0))

    # ---- Step 7: 制图 ----
    print("\n[7/7] 绘制空间分布图...")
    extent = get_extent_from_profile(ref_profile)

    # 保存 extent 供统一色标脚本使用
    np.save(os.path.join(RESULT_ROOT, f"{METHOD}_extent.npy"), np.array(extent))

    plot_mean_resilience(r_ac1_mean, r_var_mean, extent, gdf,
                         os.path.join(MAP_DIR, 'map_mean_resilience.png'))
    # plot_trend(slope_ac1_map, slope_var_map, p_ac1_map, trend_cat,
    #            extent, gdf, os.path.join(MAP_DIR, 'map_trend.png'))
    # plot_reliability(reliab, extent, gdf,
    #                  os.path.join(MAP_DIR, 'map_reliability.png'))
    # plot_ratio(ratio_map, extent, gdf,
    #            os.path.join(MAP_DIR, 'map_ratio.png'))
    # if diff_ac1 is not None:
    #     plot_diff(diff_ac1, diff_var, extent, gdf,
    #               os.path.join(MAP_DIR, 'map_diff.png'))

    # ---- 统计汇总 ----
    total_valid = success
    print("\n" + "=" * 60)
    print("           植被韧性可靠性统计")
    print("=" * 60)
    items = [
        ('总有效像元', total_valid),
        ('高置信趋势 (双显著+同号+倍数OK)', n_high_loss + n_high_gain),
        ('  其中下降', n_high_loss),
        ('  其中上升', n_high_gain),
        ('潜在趋势 (单显著+不反向+倍数OK)', n_pot_loss + n_pot_gain),
        ('  其中下降', n_pot_loss),
        ('  其中上升', n_pot_gain),
        ('无明显趋势', n_no),
        ('倍数>2 不可靠', n_bad_ratio),
        ('反向显著 不可靠', n_bad_opp),
    ]
    for label, val in items:
        pct = f'{100 * val / total_valid:.2f}%' if total_valid else '-'
        print(f"  {label:<35s} {val:>6d}  ({pct})")

    loss_total = n_high_loss + n_pot_loss
    gain_total = n_high_gain + n_pot_gain
    ratio_str = f'{loss_total / max(gain_total, 1):.2f}'
    print(f"\n  韧性下降面积 / 上升面积 = {ratio_str}")

    # 写 TXT
    summary_path = os.path.join(OUT_DIR, 'summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"植被韧性可靠性统计 ({method_label})\n")
        f.write("=" * 60 + "\n")
        for label, val in items:
            pct = f'{100 * val / total_valid:.2f}%' if total_valid else '-'
            f.write(f"  {label:<35s} {val:>6d}  ({pct})\n")
        f.write(f"\n  韧性下降面积 / 上升面积 = {ratio_str}\n")
    print(f"\n  统计已保存: {summary_path}")

    elapsed = (time.time() - t0) / 60.0
    print(f"\n  总耗时: {elapsed:.1f} 分钟")
    print(f"  输出目录: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
