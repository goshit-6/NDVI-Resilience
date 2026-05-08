# -*- coding: utf-8 -*-
"""
统一 MA 和 STL 平均韧性图色标的后处理脚本
===========================================
从 ndvi_resilience.py 保存的 npy 文件中加载数据，
对 r_ac1 和 r_var 分别计算统一 vmin/vmax（合并两方法后取 2-98 百分位），
重新生成统一色标的 map_mean_resilience.png。

输出路径: Resilience_Comparison/
"""

import os
import glob
import numpy as np
import rasterio
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 配置
# ============================================================
RESULT_ROOT = r"G:\mapdata\NDVI\Resilience_Results"
SHP_PATH = r"G:\mapdata\气候确定边界\克里金综合折算交错带S10.shp"
NDVI_DIRS = [
    r"G:\mapdata\NDVI\PKU_GIMMS_NDVI_AVHRR_MODIS_consolidated_1982_1990",
    r"G:\mapdata\NDVI\PKU_GIMMS_NDVI_AVHRR_MODIS_consolidated_1991_2000",
    r"G:\mapdata\NDVI\PKU_GIMMS_NDVI_AVHRR_MODIS_consolidated_2001_2010",
    r"G:\mapdata\NDVI\PKU_GIMMS_NDVI_AVHRR_MODIS_consolidated_2011_2022",
]
OUT_DIR = r"G:\mapdata\NDVI\Resilience_Comparison"


def get_extent_from_profile(profile):
    t = profile['transform']
    w, h = profile['width'], profile['height']
    left, top = t * (0, 0)
    right, bottom = t * (w, h)
    return [left, right, bottom, top]


def plot_mean_resilience_unified(r_ac1_mean, r_var_mean, extent, gdf,
                                  vmin_ac1, vmax_ac1, vmin_var, vmax_var,
                                  method_label, out_path):
    """绘制统一色标的平均韧性空间分布 (1x2)"""
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))

    for ax, data, title, vmin, vmax in zip(
        axes,
        [r_ac1_mean, r_var_mean],
        [r'平均韧性 $\lambda_{AC1}$', r'平均韧性 $\lambda_{Var}$'],
        [vmin_ac1, vmin_var],
        [vmax_ac1, vmax_var]
    ):
        masked = np.ma.masked_invalid(data)
        im = ax.imshow(masked, extent=extent, cmap='RdYlGn_r',
                       vmin=vmin, vmax=vmax, aspect='auto')
        gdf.boundary.plot(ax=ax, color='black', linewidth=0.6)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel('经度', fontsize=11)
        ax.set_ylabel('纬度', fontsize=11)
        plt.colorbar(im, ax=ax, shrink=0.7)

    plt.suptitle(f'北方农牧交错带 NDVI 植被韧性空间分布 ({method_label})',
                 fontsize=16, y=0.95)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"  [OK] {os.path.basename(out_path)}")


def main():
    print("=" * 60)
    print("  统一色标 — 平均韧性图后处理")
    print("=" * 60)

    # ---- 加载 npy 数据 ----
    ma_ac1_path = os.path.join(RESULT_ROOT, "A_r_ac1_mean.npy")
    ma_var_path = os.path.join(RESULT_ROOT, "A_r_var_mean.npy")
    stl_ac1_path = os.path.join(RESULT_ROOT, "B_r_ac1_mean.npy")
    stl_var_path = os.path.join(RESULT_ROOT, "B_r_var_mean.npy")

    for p in [ma_ac1_path, ma_var_path, stl_ac1_path, stl_var_path]:
        if not os.path.exists(p):
            print(f"  [错误] 缺少文件: {p}")
            print("  请先运行 METHOD='A' 和 METHOD='B' 的 ndvi_resilience.py")
            return

    print("\n[1/3] 加载数据...")
    ma_ac1 = np.load(ma_ac1_path)
    ma_var = np.load(ma_var_path)
    stl_ac1 = np.load(stl_ac1_path)
    stl_var = np.load(stl_var_path)
    print(f"  MA  r_ac1 形状: {ma_ac1.shape}")
    print(f"  MA  r_var 形状: {ma_var.shape}")
    print(f"  STL r_ac1 形状: {stl_ac1.shape}")
    print(f"  STL r_var 形状: {stl_var.shape}")

    # ---- 获取 extent 和 SHP ----
    print("\n[2/3] 获取地理范围...")
    # 从 ndvi_resilience.py 保存的 extent 文件加载（SHP 裁剪后的实际范围）
    extent_path = os.path.join(RESULT_ROOT, "A_extent.npy")
    if os.path.exists(extent_path):
        extent = np.load(extent_path).tolist()
    else:
        # 回退：从 STL 的 extent 加载
        extent_path = os.path.join(RESULT_ROOT, "B_extent.npy")
        extent = np.load(extent_path).tolist()
    gdf = gpd.read_file(SHP_PATH)
    print(f"  extent: {extent}")

    # ---- 计算统一色标范围 ----
    print("\n[3/3] 计算统一色标并绘图...")

    # r_ac1: 合并 MA 和 STL 有效值
    ac1_valid = np.concatenate([
        ma_ac1[~np.isnan(ma_ac1)],
        stl_ac1[~np.isnan(stl_ac1)]
    ])
    vmin_ac1, vmax_ac1 = np.percentile(ac1_valid, [2, 98])
    print(f"  r_ac1 统一色标: [{vmin_ac1:.4f}, {vmax_ac1:.4f}]")

    # r_var: 合并 MA 和 STL 有效值
    var_valid = np.concatenate([
        ma_var[~np.isnan(ma_var)],
        stl_var[~np.isnan(stl_var)]
    ])
    vmin_var, vmax_var = np.percentile(var_valid, [2, 98])
    print(f"  r_var 统一色标: [{vmin_var:.4f}, {vmax_var:.4f}]")

    os.makedirs(OUT_DIR, exist_ok=True)

    # 绘制 MA
    plot_mean_resilience_unified(
        ma_ac1, ma_var, extent, gdf,
        vmin_ac1, vmax_ac1, vmin_var, vmax_var,
        '月气候态+线性去趋势 (方法A)',
        os.path.join(OUT_DIR, 'map_mean_resilience_MA.png')
    )

    # 绘制 STL
    plot_mean_resilience_unified(
        stl_ac1, stl_var, extent, gdf,
        vmin_ac1, vmax_ac1, vmin_var, vmax_var,
        'STL分解 (方法B)',
        os.path.join(OUT_DIR, 'map_mean_resilience_STL.png')
    )

    print(f"\n  输出目录: {OUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
