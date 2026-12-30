# ============================================================
# 阶段3b：残差随机森林学习曲线
# 说明：前面 1.py 做了四组对比和特征重要性，老师要求看“过拟合/欠拟合”、
# 学习曲线和参数影响。所以我单独写这个脚本，用 TimeSeriesSplit 画学习曲线。
# 注释里记了我当时的想法和踩过的坑。
# ============================================================

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, learning_curve
from sklearn.preprocessing import StandardScaler

# 和前面一样，不设中文字体会显示方块，负号也容易乱码
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ========== 0. 路径 ==========
# 直接读阶段1+2处理好的 nc，不用再重复做DEM聚合和插值
base_dir = r"D:\weather_lanzhou\data"
nc_path  = os.path.join(base_dir, "processed", "stage1_stage2.nc")
fig_dir  = os.path.join(base_dir, "fig")
out_dir  = os.path.join(base_dir, "processed")
os.makedirs(fig_dir, exist_ok=True)
os.makedirs(out_dir, exist_ok=True)

# ========== 1. 读取 ==========
# lat/lon 先排序，保证方向一致，不然 meshgrid 和后面的图会错位
ds = xr.open_dataset(nc_path).sortby("lat").sortby("lon")
n_time, n_lat, n_lon = ds.sizes["time"], ds.sizes["lat"], ds.sizes["lon"]

# ========== 2. 构造特征表（与 stage3a 一致） ==========
# 为了和前面主实验的特征口径保持一致，这里重建同样的 18 个特征。
# 我一开始只用了 10 个特征，后来发现和 1.py 不一致，对比不公平，就补齐了。
lat_grid, lon_grid = np.meshgrid(ds.lat.values, ds.lon.values, indexing="ij")
time_vals = pd.to_datetime(ds.time.values)

lon_flat     = np.tile(lon_grid.flatten(), n_time)
lat_flat     = np.tile(lat_grid.flatten(), n_time)
elev_flat    = np.tile(ds["elev_mean"].values.flatten(), n_time)
elevstd_flat = np.tile(ds["elev_std"].values.flatten(), n_time)

month_flat = np.repeat(time_vals.month.values, n_lat * n_lon)
doy_flat   = np.repeat(time_vals.dayofyear.values, n_lat * n_lon)
hour_flat  = np.repeat(time_vals.hour.values, n_lat * n_lon)

df = pd.DataFrame({
    "time": np.repeat(time_vals.values, n_lat * n_lon),
    "lon": lon_flat, "lat": lat_flat,
    "elev_mean": elev_flat, "elev_std": elevstd_flat,
    "month": month_flat, "doy": doy_flat, "hour": hour_flat,
    "sin_doy": np.sin(2*np.pi*doy_flat/365.0),
    "cos_doy": np.cos(2*np.pi*doy_flat/365.0),
    "sin_hour": np.sin(2*np.pi*hour_flat/24.0),
    "cos_hour": np.cos(2*np.pi*hour_flat/24.0),
    "era_t2m": ds["t2m_era_interp"].values.flatten(),
    "residual": ds["residual"].values.flatten(),  # 学习曲线的目标
    "t2m_land": ds["t2m_land"].values.flatten(),
})

for v in ["era_u10", "era_v10", "era_d2m", "era_sp"]:
    if v in ds:
        df[v] = ds[v].values.flatten()

# 露点 K 转 ℃，构造露点差；风分量合成风速
if "era_d2m" in df.columns:
    df["era_d2m_c"] = df["era_d2m"] - 273.15
    df["dewpoint_diff"] = df["era_d2m_c"] - df["era_t2m"]
if "era_u10" in df.columns and "era_v10" in df.columns:
    df["wind_speed"] = np.sqrt(df["era_u10"]**2 + df["era_v10"]**2)

df = df.dropna().reset_index(drop=True)

# 学习曲线只看训练集（1-3月），测试集4月不参与曲线计算
train_mask = df["month"] <= 3

feature_cols = [
    "lon", "lat", "elev_mean", "elev_std",
    "month", "doy", "hour", "sin_doy", "cos_doy", "sin_hour", "cos_hour",
    "era_t2m", "era_u10", "era_v10", "era_d2m_c", "era_sp",
    "dewpoint_diff", "wind_speed"
]
feature_cols = [c for c in feature_cols if c in df.columns]

# 取前 10 万行，保持时间顺序
# 我本来想用全量，但 learning_curve 要重复训练很多次，太慢了。
# 注意这里按顺序取前10万，没有随机抽样，因为后面的 TimeSeriesSplit 依赖时间顺序。
X_train_all = df.loc[train_mask, feature_cols]
y_train_all = df.loc[train_mask, "residual"]
sub_n = min(100000, len(X_train_all))
X_sub = X_train_all.iloc[:sub_n].reset_index(drop=True)
y_sub = y_train_all.iloc[:sub_n].reset_index(drop=True)
print(f"学习曲线样本数: {len(X_sub)}")

X_s = StandardScaler().fit_transform(X_sub)

# 和 1.py 主实验用相同的树参数（150棵、深度12），保证口径一致
rf = RandomForestRegressor(
    n_estimators=150, max_depth=12, random_state=42, n_jobs=-1
)
# 一开始我用了5折，结果第一折训练样本太少，验证R²出现负数，图很难看。
# 查了发现是时序CV的“冷启动”，所以改成3折，并让训练起点从30%开始。
tscv = TimeSeriesSplit(n_splits=3)
train_sizes_frac = np.linspace(0.3, 1.0, 6)

# ---------- MSE 曲线 ----------
# learning_curve 返回的是 neg_mean_squared_error，所以要取负号变回正MSE。
train_sizes, tr_mse_raw, va_mse_raw = learning_curve(
    rf, X_s, y_sub, cv=tscv,
    scoring="neg_mean_squared_error",
    train_sizes=train_sizes_frac,
    n_jobs=1
)
tr_mse = -tr_mse_raw.mean(axis=1)
va_mse = -va_mse_raw.mean(axis=1)

# ---------- R² 曲线 ----------
# 再算一遍 R² 曲线，因为 MSE 看趋势，R² 更直观能看出可解释方差。
train_sizes2, tr_r2_raw, va_r2_raw = learning_curve(
    rf, X_s, y_sub, cv=tscv,
    scoring="r2",
    train_sizes=train_sizes_frac,
    n_jobs=1
)
tr_r2 = tr_r2_raw.mean(axis=1)
va_r2 = va_r2_raw.mean(axis=1)

# 把数值也存成csv，方便报告里引用，也方便检查有没有算错
curve_df = pd.DataFrame({
    "train_size": train_sizes,
    "train_mse": tr_mse, "val_mse": va_mse,
    "train_r2": tr_r2, "val_r2": va_r2,
    "r2_gap": tr_r2 - va_r2
})
curve_df.to_csv(os.path.join(out_dir, "stage3b_learning_curve_values.csv"),
                index=False, encoding="utf-8-sig")
print("\n学习曲线数值：")
print(curve_df.to_string(index=False))

# ---------- 画图 ----------
# 我画三张图：MSE 曲线、R² 曲线、训练-验证R²差距（过拟合间隙）。
# gap 这张是后来加的，因为老师强调要讨论偏差-方差和过拟合。
fig, axes = plt.subplots(1, 3, figsize=(21, 6))

axes[0].plot(train_sizes, tr_mse, "o-", label="训练集")
axes[0].plot(train_sizes, va_mse, "o-", label="验证集")
axes[0].set_title("残差RF学习曲线（MSE）")
axes[0].set_xlabel("训练样本数"); axes[0].set_ylabel("MSE (℃²)")
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(train_sizes2, tr_r2, "o-", label="训练集")
axes[1].plot(train_sizes2, va_r2, "o-", label="验证集")
axes[1].set_title("残差RF学习曲线（R²）")
axes[1].set_xlabel("训练样本数"); axes[1].set_ylabel("R²")
axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(train_sizes, tr_r2 - va_r2, "o-", color="crimson")
axes[2].set_title("训练-验证 R² 差距（过拟合间隙）")
axes[2].set_xlabel("训练样本数"); axes[2].set_ylabel("R² gap")
axes[2].grid(alpha=0.3)

plt.tight_layout()
save_path = os.path.join(fig_dir, "stage3_learning_curves.png")
plt.savefig(save_path, dpi=180, bbox_inches="tight")
plt.show()
print(f"\n✅ 学习曲线图已保存: {save_path}")