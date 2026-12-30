# ============================================================
# 气温统计降尺度：阶段3a
# 说明：这份脚本我先从原始 ERA5/ERA5-Land/DEM 对齐网格，做出物理基线，
# 再比较四种方法。注释里记下了我当时的想法和踩过的坑，方便老师看我思路。
# ============================================================

import os
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# 中文显示设置：一开始图里中文变方块，查了以后知道要设字体和负号
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ========== 0. 路径配置 ==========
# 我把数据都放在 data 下面：0.25 是粗尺度 ERA5，0.1 是 ERA5-Land 标签，dem 是30m地形
# processed 和 fig 是输出目录，用 os.makedirs 自动建，避免手动建目录漏掉
base_dir = r"D:\weather_lanzhou\data"
nc_path  = os.path.join(base_dir, "processed", "stage1_stage2.nc")
fig_dir  = os.path.join(base_dir, "fig")
out_dir  = os.path.join(base_dir, "processed")
os.makedirs(fig_dir, exist_ok=True)
os.makedirs(out_dir, exist_ok=True)

# ========== 1. 读取阶段1+2结果 ==========
# 这里读的是前面已经对齐好、算好 T_base 和 residual 的 nc 文件。
# 我用 sortby 把 lat/lon 都排成升序，因为后面 np.meshgrid 需要一致方向，
# 一开始没排序，图上下翻转了，检查了很久才发现。
ds = xr.open_dataset(nc_path).sortby("lat").sortby("lon")
n_time, n_lat, n_lon = ds.sizes["time"], ds.sizes["lat"], ds.sizes["lon"]

# ========== 2. 构造特征表 ==========
# 我的想法：把三维数组 (time, lat, lon) 拉平成一行一个样本，方便 pandas 处理。
# meshgrid 生成经纬度格网，flatten 后按 tile 复制 n_time 次，和 xarray 的维度顺序对齐。
lat_grid, lon_grid = np.meshgrid(ds.lat.values, ds.lon.values, indexing="ij")
time_vals = pd.to_datetime(ds.time.values)

lon_flat   = np.tile(lon_grid.flatten(), n_time)
lat_flat   = np.tile(lat_grid.flatten(), n_time)
elev_flat  = np.tile(ds["elev_mean"].values.flatten(), n_time)
elevstd_flat = np.tile(ds["elev_std"].values.flatten(), n_time)

# 时间特征：我一开始只用了 month/doy/hour，后来觉得直接给数字模型可能学不好循环，
# 比如 12 月和 1 月其实相邻，但数字差很大，所以又加了 sin/cos 周期编码。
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
    "era_t2m": ds["t2m_era_interp"].values.flatten(),  # 插值后的粗尺度气温
    "T_base": ds["T_base"].values.flatten(),           # 物理基线
    "t2m_land": ds["t2m_land"].values.flatten(),       # 0.1°标签，也就是我们要预测的真值
    "residual": ds["residual"].values.flatten(),       # 残差 = 标签 - 基线
})

# 把 ERA5 其他变量也放进来。风分量单独看不太直观，所以我合成风速试试。
for v in ["era_u10", "era_v10", "era_d2m", "era_sp"]:
    if v in ds:
        df[v] = ds[v].values.flatten()

# 露点 d2m 原来单位是 K，我先转成摄氏度；
# 然后觉得直接给 d2m 和 t2m 会共线，就改成露点差，物理上更合理。
if "era_d2m" in df.columns:
    df["era_d2m_c"] = df["era_d2m"] - 273.15
    df["dewpoint_diff"] = df["era_d2m_c"] - df["era_t2m"]

if "era_u10" in df.columns and "era_v10" in df.columns:
    df["wind_speed"] = np.sqrt(df["era_u10"]**2 + df["era_v10"]**2)

# 这里我一开始直接 dropna 后拿原长度切片，结果时间掩码错位了，
# 查了很久才发现是因为 dropna 让行数变少。现在先 dropna 再 reset_index。
df = df.dropna().reset_index(drop=True)
print(f"总样本: {len(df)}")

# ========== 3. 时间划分 ==========
# 我特意用时间划分，不用随机划分：因为这是时间序列，随机划分会把未来信息泄漏到训练里。
# 1-3 月训练，4 月测试，模拟“用过去预测未来”。
train_mask = df["month"] <= 3
test_mask  = df["month"] == 4
print(f"训练集: {train_mask.sum()}，测试集: {test_mask.sum()}")

# 特征列表：最后我用的是这18个，经纬度我犹豫过要不要放，后来看重要性不高但有一点，就留着了。
feature_cols = [
    "lon", "lat", "elev_mean", "elev_std",
    "month", "doy", "hour", "sin_doy", "cos_doy", "sin_hour", "cos_hour",
    "era_t2m", "era_u10", "era_v10", "era_d2m_c", "era_sp",
    "dewpoint_diff", "wind_speed"
]
feature_cols = [c for c in feature_cols if c in df.columns]
print("特征:", feature_cols)

X_train = df.loc[train_mask, feature_cols]
y_train_temp = df.loc[train_mask, "t2m_land"]
y_train_res  = df.loc[train_mask, "residual"]
X_test  = df.loc[test_mask, feature_cols]
y_test_temp = df.loc[test_mask, "t2m_land"]

# 标准化：树模型其实不需要，但我觉得加上以后对比更规范，也方便以后加其他模型。
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# 指标打印函数：我一开始只用准确率，后来发现气温是回归，不能用准确率，
# 所以改成 MAE/RMSE/R² 这三个。
def metrics(y_true, y_pred, name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"{name}: MAE={mae:.3f}℃, RMSE={rmse:.3f}℃, R²={r2:.4f}")
    return {"方法": name, "MAE": mae, "RMSE": rmse, "R2": r2}

# ========== 4. 四组对比 ==========
# 我的想法：不能只做一个模型，要对比才有说服力。
# ① 纯插值：最弱基线
# ② 插值+直减率：物理基线（常数直减率）
# ③ 直接 RF 回归温度：端到端机器学习
# ④ 基线+RF 残差：我提出的两阶段方法
print("\n===== 四组对比（测试集=4月） =====")
results = []
results.append(metrics(y_test_temp, df.loc[test_mask, "era_t2m"], "① 纯双线性插值"))
results.append(metrics(y_test_temp, df.loc[test_mask, "T_base"], "② 插值+直减率(物理基线)"))

# 这里我第一次跑很久，后来发现 n_jobs=-1 开并行会快很多；
# 之前为了避开中文路径报错设了 n_jobs=1，但其实是输出路径问题，不是并行的问题。
rf_direct = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
rf_direct.fit(X_train_s, y_train_temp)
pred_direct = rf_direct.predict(X_test_s)
results.append(metrics(y_test_temp, pred_direct, "③ 直接RF回归温度"))

# 主方法：先让物理基线打底，RF 学残差，再相加
print("④ 开始训练残差RF（并行，预计1-2分钟）...")
rf_res = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1)
rf_res.fit(X_train_s, y_train_res)
pred_res = rf_res.predict(X_test_s)
pred_main = df.loc[test_mask, "T_base"].values + pred_res
results.append(metrics(y_test_temp, pred_main, "④ T_base+RF残差(主方法)"))

res_df = pd.DataFrame(results)
print("\n", res_df.to_string(index=False))
res_df.to_csv(os.path.join(out_dir, "stage3_model_comparison.csv"), index=False, encoding="utf-8-sig")

# ========== 5. 海拔分层误差 ==========
# 老师说要看业务意义，我就想高海拔是不是更难？
# 所以按海拔分三段，分别看基线和主方法的 MAE，看残差学习在高海拔有没有改善。
print("\n===== 海拔分层误差 =====")
elev_test = df.loc[test_mask, "elev_mean"].values
bins = [0, 1800, 2600, 5000]
labels = ["低海拔(<1800m)", "中海拔(1800-2600m)", "高海拔(>2600m)"]
elev_group = pd.cut(elev_test, bins=bins, labels=labels)

for g in labels:
    m = elev_group == g
    if m.sum() == 0: continue
    mae_base = mean_absolute_error(y_test_temp[m], df.loc[test_mask, "T_base"].values[m])
    mae_main = mean_absolute_error(y_test_temp[m], pred_main[m])
    print(f"{g}: 样本={m.sum()}, 基线MAE={mae_base:.3f}, 主方法MAE={mae_main:.3f}")

# ========== 6. 特征重要性 ==========
# 我很好奇模型到底主要靠什么特征学残差，是时间还是地形还是粗尺度气温，
# 所以把 feature_importances_ 排序打印出来并画图。
imp = pd.Series(rf_res.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\n特征重要性 Top10:")
print(imp.head(10))
imp.to_csv(os.path.join(out_dir, "stage3_feature_importance.csv"), encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(10, 6))
imp.sort_values().plot.barh(ax=ax, color="#4c72b0")
ax.set_title("残差随机森林特征重要性")
ax.set_xlabel("重要性")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "stage3_feature_importance.png"), dpi=180, bbox_inches="tight")
plt.show()

# ========== 7. 保存测试集预测 ==========
# 把测试集预测保存下来，后面画空间残差图和自编算法对比可以直接读，不用重复训练。
out_pred = df.loc[test_mask, ["time", "lat", "lon", "elev_mean", "t2m_land", "T_base"]].copy()
out_pred["pred_interp"] = df.loc[test_mask, "era_t2m"].values
out_pred["pred_direct_rf"] = pred_direct
out_pred["pred_main"] = pred_main
out_pred.to_csv(os.path.join(out_dir, "stage3_test_predictions.csv"), index=False, encoding="utf-8-sig")

print("\n✅ 阶段3a 完成")