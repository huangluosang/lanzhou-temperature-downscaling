# ============================================================
# 阶段1+2：数据预处理 + 物理基线 + 残差标签
# 说明：这份脚本把 ERA5 0.25°、ERA5-Land 0.1°、30m DEM 对齐到同一网格，
# 算物理基线和残差标签，保存成 stage1_stage2.nc 供后面训练用。
# 注释里记了我当时的想法和踩坑过程。
# ============================================================

import os
import glob
import numpy as np
import xarray as xr
import pandas as pd

# ========== 0. 路径配置 ==========
# 数据都放在 data 下：0.25 是粗尺度 ERA5，0.1 是 ERA5-Land，dem 是30m地形
# processed 用来放中间结果，没有的话自动建
base_dir  = r"D:\weather_lanzhou\data"
era5_path = os.path.join(base_dir, "era5", "0.25", "data_stream-oper_stepType-instant.nc")
land_dir  = os.path.join(base_dir, "era5", "0.1")
dem_path  = os.path.join(base_dir, "dem", "lanzhou_cop30.nc")
out_dir   = os.path.join(base_dir, "processed")
os.makedirs(out_dir, exist_ok=True)

# ========== 1. 读取 ERA5 0.25° ==========
# 一开始我没注意坐标名，不同文件可能叫 lat/latitude/time/valid_time，
# 所以先把维度统一 rename 成 time/lat/lon，不然后面 interp 会报错。
ds_era = xr.open_dataset(era5_path)
rn = {}
for d in ds_era.dims:
    if "time" in d.lower(): rn[d] = "time"
    elif "lat" in d.lower(): rn[d] = "lat"
    elif "lon" in d.lower(): rn[d] = "lon"
ds_era = ds_era.rename(rn)

# 我发现有些数据纬度是降序（36.5→35.5），插值前必须升序，否则图会上下颠倒。
if ds_era.lat.values[0] > ds_era.lat.values[-1]:
    ds_era = ds_era.sortby("lat")

# ========== 2. 读取并合并 ERA5-Land 0.1° ==========
# 我下载了 4 个 nc 文件（1-4月），这里自动 glob 全部读进来，按时间拼起来。
land_files = sorted(glob.glob(os.path.join(land_dir, "*.nc")))
ds_list = []
for f in land_files:
    ds = xr.open_dataset(f)
    rn = {}
    for d in ds.dims:
        if "time" in d.lower(): rn[d] = "time"
        elif "lat" in d.lower(): rn[d] = "lat"
        elif "lon" in d.lower(): rn[d] = "lon"
    ds = ds.rename(rn)
    # 变量名有的叫 2m_temperature，有的叫 t2m，我统一改名叫 t2m_land
    if "2m_temperature" in ds.data_vars:
        ds = ds.rename({"2m_temperature": "t2m_land"})
    elif "t2m" in ds.data_vars and "t2m_land" not in ds.data_vars:
        ds = ds.rename({"t2m": "t2m_land"})
    ds_list.append(ds)

# concat 后可能时间重复，我用 np.unique 去重。
ds_land = xr.concat(ds_list, dim="time").sortby("time")
_, idx = np.unique(ds_land.time.values, return_index=True)
ds_land = ds_land.isel(time=np.sort(idx))

# 原始 t2m 是开尔文，我减 273.15 转成摄氏度，不然和物理基线单位对不上。
ds_land["t2m_land"] = ds_land["t2m_land"] - 273.15

if ds_land.lat.values[0] > ds_land.lat.values[-1]:
    ds_land = ds_land.sortby("lat")

# ========== 3. 时间对齐 ==========
# 两个数据的时间戳可能不完全一致，我取交集，保证每个时次都有配对。
common_time = np.intersect1d(ds_era.time.values, ds_land.time.values)
ds_era  = ds_era.sel(time=common_time)
ds_land = ds_land.sel(time=common_time)

# ========== 4. ERA5 0.25° 插值到 0.1° ==========
# 我的想法：以 ERA5-Land 0.1° 网格作为基准网格，ERA5 粗尺度用双线性插值拉过来。
target_lat = ds_land.lat.values
target_lon = ds_land.lon.values
ds_era_interp = ds_era.interp(lat=target_lat, lon=target_lon, method="linear")
t2m_era_interp = ds_era_interp["t2m"] - 273.15  # 也转摄氏度

# ========== 5. DEM 聚合 ==========
# 这一步我花了不少时间：30m DEM 太大，先裁剪到目标区域附近，再分箱聚合到0.1°。
ds_dem = xr.open_dataset(dem_path)
dem_var = "elevation" if "elevation" in ds_dem.data_vars else list(ds_dem.data_vars)[0]
elev = ds_dem[dem_var]

# DEM 的坐标名可能是 lat/lon 或 y/x，这里我统一成 lat/lon。
rn = {}
for d in elev.dims:
    if "lat" in d.lower() or d.lower() == "y": rn[d] = "lat"
    elif "lon" in d.lower() or d.lower() == "x": rn[d] = "lon"
elev = elev.rename(rn)
if elev.lat.values[0] > elev.lat.values[-1]:
    elev = elev.sortby("lat")
if elev.lon.values[0] > elev.lon.values[-1]:
    elev = elev.sortby("lon")

# 裁剪到目标网格外面多留 0.1°，避免边缘像素刚好落在范围外
lat_min, lat_max = float(target_lat.min()) - 0.1, float(target_lat.max()) + 0.1
lon_min, lon_max = float(target_lon.min()) - 0.1, float(target_lon.max()) + 0.1
elev = elev.sel(lat=slice(lat_min, lat_max), lon=slice(lon_min, lon_max))

lat_vals = elev.lat.values
lon_vals = elev.lon.values
dem_vals = elev.values

# ---- 5.1 聚合到 0.1° ----
# 我一开始用 np.ix_ 配布尔 mask，结果行为不稳定，后来改成 np.digitize 分箱，
# 每个格点取落入其中的 DEM 像素的均值和标准差。
lat_edges = np.append(target_lat - 0.05, target_lat[-1] + 0.05)
lon_edges = np.append(target_lon - 0.05, target_lon[-1] + 0.05)
lat_bin = np.digitize(lat_vals, lat_edges) - 1
lon_bin = np.digitize(lon_vals, lon_edges) - 1

n_lat, n_lon = len(target_lat), len(target_lon)
elev_mean = np.full((n_lat, n_lon), np.nan)
elev_std  = np.full((n_lat, n_lon), np.nan)

for i in range(n_lat):
    li = np.where(lat_bin == i)[0]
    if li.size == 0: continue
    for j in range(n_lon):
        lj = np.where(lon_bin == j)[0]
        if lj.size == 0: continue
        sub = dem_vals[np.ix_(li, lj)]
        sub = sub[np.isfinite(sub)]
        if sub.size:
            elev_mean[i, j] = sub.mean()
            elev_std[i, j] = sub.std()

elev_mean_da = xr.DataArray(elev_mean, coords={"lat": target_lat, "lon": target_lon}, dims=["lat", "lon"])
elev_std_da  = xr.DataArray(elev_std,  coords={"lat": target_lat, "lon": target_lon}, dims=["lat", "lon"])

# ---- 5.2 聚合到 0.25° ----
# 这里我踩过一个坑：之前用 0.1° 均值 coarsen(2,2) 得到0.25°，
# 但 11×21 是奇数，trim 会丢边缘，插值回去边缘出现NaN。
# 所以改成用 30m DEM 直接按 ERA5 0.25° 网格分箱，保证范围完整。
lat_025 = ds_era.lat.values
lon_025 = ds_era.lon.values
lat_edges_025 = np.append(lat_025 - 0.125, lat_025[-1] + 0.125)
lon_edges_025 = np.append(lon_025 - 0.125, lon_025[-1] + 0.125)
lat_bin_025 = np.digitize(lat_vals, lat_edges_025) - 1
lon_bin_025 = np.digitize(lon_vals, lon_edges_025) - 1

elev_025_arr = np.full((len(lat_025), len(lon_025)), np.nan)
for i in range(len(lat_025)):
    li = np.where(lat_bin_025 == i)[0]
    if li.size == 0: continue
    for j in range(len(lon_025)):
        lj = np.where(lon_bin_025 == j)[0]
        if lj.size == 0: continue
        sub = dem_vals[np.ix_(li, lj)]
        sub = sub[np.isfinite(sub)]
        if sub.size:
            elev_025_arr[i, j] = sub.mean()

elev_025_da = xr.DataArray(elev_025_arr, coords={"lat": lat_025, "lon": lon_025}, dims=["lat", "lon"])

# 把 0.25° 海拔插值回 0.1° 网格，和 0.1° 海拔做差值，算地形订正量。
elev_025_interp = elev_025_da.interp(lat=target_lat, lon=target_lon, method="linear")
# 保险起见，如果边缘还有NaN，用 nearest 补上。
if elev_025_interp.isnull().any():
    elev_025_interp = elev_025_interp.fillna(
        elev_025_da.interp(lat=target_lat, lon=target_lon, method="nearest")
    )

# ========== 6. 物理基线 ==========
# 公式：T_base = T_interp + Γ × (z_0.1 − z_0.25)
# Γ 我查了常见值，取 -0.0065 ℃/m，也就是每升高100m降0.65℃。
Gamma = -0.0065
T_base = t2m_era_interp + Gamma * (elev_mean_da - elev_025_interp)
T_base.name = "T_base"

# ========== 7. 残差标签 ==========
# 残差 = 真实0.1°标签 − 物理基线，RF要学的是这个残差，而不是温度本身。
# 这样物理基线打底，ML只补偏差，我觉得比直接回归温度好解释。
residual = ds_land["t2m_land"] - T_base
residual.name = "residual"

# ========== 8. 保存 ==========
# 把后面训练需要的东西打包成一个 nc：标签、基线、残差、地形、插值后的ERA5。
# 这样后面 stage3a/3b/4 直接读，不用重复处理。
ds_out = xr.Dataset({
    "t2m_land": ds_land["t2m_land"],
    "T_base": T_base,
    "residual": residual,
    "elev_mean": elev_mean_da,
    "elev_std": elev_std_da,
    "t2m_era_interp": t2m_era_interp,
})
for v in ["u10", "v10", "d2m", "sp"]:
    if v in ds_era_interp:
        ds_out[f"era_{v}"] = ds_era_interp[v]

out_path = os.path.join(out_dir, "stage1_stage2.nc")
ds_out.to_netcdf(out_path)
print("✅ 已保存:", out_path)
print("NaN比例:", float(residual.isnull().mean()))