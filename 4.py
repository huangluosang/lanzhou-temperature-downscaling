# ============================================================
# 阶段4：自编 CART + Bagging 随机森林，并与 sklearn 对比
# 说明：考试要求不能只调包，必须自己实现核心（节点分裂、Bootstrap、特征随机），
# 还要写公式、和 sklearn 对比、做参数消融。这里是我自己手写的树和森林，
# 注释记录了我的实现思路和踩坑，方便老师看个人理解。
# ============================================================

import os
import time
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

# 中文字体与负号（不设的话图中文字是方块）
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ========== 0. 路径 ==========
# 还是读前面处理好的 nc 和 csv，避免重新做预处理
base_dir = r"D:\weather_lanzhou\data"
nc_path  = os.path.join(base_dir, "processed", "stage1_stage2.nc")
pred_csv = os.path.join(base_dir, "processed", "stage3_test_predictions.csv")
comp_csv = os.path.join(base_dir, "processed", "stage3_model_comparison.csv")
fig_dir  = os.path.join(base_dir, "fig")
out_dir  = os.path.join(base_dir, "processed")
os.makedirs(fig_dir, exist_ok=True)
os.makedirs(out_dir, exist_ok=True)

# ========== 1. 读数据 ==========
# 和前面一样，先排序再用 meshgrid 展平，保证样本顺序一致
ds = xr.open_dataset(nc_path).sortby("lat").sortby("lon")
n_time, n_lat, n_lon = ds.sizes["time"], ds.sizes["lat"], ds.sizes["lon"]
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
    "residual": ds["residual"].values.flatten(),
    "t2m_land": ds["t2m_land"].values.flatten(),
    "T_base": ds["T_base"].values.flatten(),
})
for v in ["era_u10", "era_v10", "era_d2m", "era_sp"]:
    if v in ds:
        df[v] = ds[v].values.flatten()

# 构造露点差和风速（和前面一致，保持特征口径一致）
if "era_d2m" in df.columns:
    df["era_d2m_c"] = df["era_d2m"] - 273.15
    df["dewpoint_diff"] = df["era_d2m_c"] - df["era_t2m"]
if "era_u10" in df.columns and "era_v10" in df.columns:
    df["wind_speed"] = np.sqrt(df["era_u10"]**2 + df["era_v10"]**2)

df = df.dropna().reset_index(drop=True)
train_mask = df["month"] <= 3
test_mask  = df["month"] == 4

feature_cols = [
    "lon", "lat", "elev_mean", "elev_std",
    "month", "doy", "hour", "sin_doy", "cos_doy", "sin_hour", "cos_hour",
    "era_t2m", "era_u10", "era_v10", "era_d2m_c", "era_sp",
    "dewpoint_diff", "wind_speed"
]
feature_cols = [c for c in feature_cols if c in df.columns]

# ========== 2. 子采样 ==========
# 自编的纯 Python 树如果全量 50 万行训练会很慢，所以我用 6 万训练、2 万测试来对比。
# 注意：为了和 sklearn 公平对比，两个模型用完全相同的子样本和相同参数。
# 按时间顺序取前面一段，不随机抽，保持时序性。
train_idx = df.index[train_mask].values
test_idx  = df.index[test_mask].values
n_tr, n_te = min(60000, len(train_idx)), min(20000, len(test_idx))
tr_sub = train_idx[:n_tr]
te_sub = test_idx[:n_te]

X_train = df.loc[tr_sub, feature_cols].values
y_train_res = df.loc[tr_sub, "residual"].values
X_test = df.loc[te_sub, feature_cols].values
y_test_res = df.loc[te_sub, "residual"].values
y_test_temp = df.loc[te_sub, "t2m_land"].values
tbase_test = df.loc[te_sub, "T_base"].values

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)
print(f"优化阶段4样本: 训练={len(X_train_s)}, 测试={len(X_test_s)}")

# ==========================================================
# 3. 自编 CART + Bagging RF
# ==========================================================
# 我的思路：先写一棵 CART 回归树，节点分裂按 MSE 增益最大选特征和阈值；
# 再写随机森林，做 Bootstrap 抽样 + 每个节点随机抽一部分特征。
# 关键公式：Δ = MSE_parent - (n_L/n)*MSE_L - (n_R/n)*MSE_R
class MyDecisionTreeRegressor:
    def __init__(self, max_depth=10, min_samples_split=20,
                 min_samples_leaf=10, max_features=None, random_state=None):
        self.max_depth = max_depth              # 最大深度，防止过深过拟合
        self.min_samples_split = min_samples_split  # 节点样本太少就不再分
        self.min_samples_leaf = min_samples_leaf    # 叶子最少样本数
        self.max_features = max_features        # 每次分裂考虑的特征数
        self.random_state = random_state
        self.tree = None

    def _mse_gain(self, y, left_mask, right_mask):
        # 计算按当前阈值分裂后 MSE 减少多少，也就是分裂增益
        n = len(y)
        n_l, n_r = left_mask.sum(), right_mask.sum()
        if n_l == 0 or n_r == 0: return 0.0
        return np.var(y) - (n_l/n)*np.var(y[left_mask]) - (n_r/n)*np.var(y[right_mask])

    def _best_split(self, X, y, feat_idx):
        # 遍历候选特征和候选阈值，找增益最大的分裂。
        # 一开始我试过全排序找阈值，但太慢了，后来改成取分位数候选（10%~90%），
        # 牺牲一点精度换速度，老师如果问可以说清楚这是近似搜索。
        best_gain, best_feat, best_thr = 0.0, None, None
        for f in feat_idx:
            x = X[:, f]
            thresholds = np.unique(np.percentile(x, [10,25,40,50,60,75,90]))
            for thr in thresholds:
                left = x <= thr
                # 左右叶子都要满足最少样本数限制
                if left.sum() < self.min_samples_leaf or (~left).sum() < self.min_samples_leaf:
                    continue
                gain = self._mse_gain(y, left, ~left)
                if gain > best_gain:
                    best_gain, best_feat, best_thr = gain, f, thr
        return best_feat, best_thr, best_gain

    def _build(self, X, y, depth):
        # 递归建树。停止条件：到最大深度 / 样本太少 / 方差几乎为0
        if (depth >= self.max_depth) or (len(y) < self.min_samples_split) or (np.std(y) < 1e-8):
            return {"leaf": True, "value": float(np.mean(y))}  # 叶子用均值预测
        n_feat = X.shape[1]
        # 特征随机：如果设了 max_features，就随机抽一部分特征来选分裂
        if self.max_features is None or self.max_features >= n_feat:
            feat_idx = np.arange(n_feat)
        else:
            feat_idx = np.random.choice(n_feat, self.max_features, replace=False)
        feat, thr, gain = self._best_split(X, y, feat_idx)
        if feat is None or gain <= 1e-8:
            return {"leaf": True, "value": float(np.mean(y))}
        left_mask = X[:, feat] <= thr
        # 用 dict 存树结构：叶子存value，内部节点存feat/thr/左右子树
        return {
            "leaf": False, "feat": feat, "thr": thr,
            "left": self._build(X[left_mask], y[left_mask], depth+1),
            "right": self._build(X[~left_mask], y[~left_mask], depth+1),
        }

    def fit(self, X, y):
        if self.random_state is not None:
            np.random.seed(self.random_state)
        self.tree = self._build(X, y, 0)
        return self

    def _predict_one(self, x):
        # 一个样本从根节点往下走，直到叶子，返回叶子均值
        node = self.tree
        while not node["leaf"]:
            node = node["left"] if x[node["feat"]] <= node["thr"] else node["right"]
        return node["value"]

    def predict(self, X):
        return np.array([self._predict_one(x) for x in X])


class MyRandomForestRegressor:
    def __init__(self, n_estimators=30, max_depth=10, max_features="sqrt",
                 min_samples_split=20, min_samples_leaf=10, random_state=42):
        self.n_estimators = n_estimators  # 树的棵数
        self.max_depth = max_depth
        self.max_features = max_features  # "sqrt" 表示每次分裂抽 sqrt(特征数) 个特征
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        rng = np.random.RandomState(self.random_state)
        n, d = X.shape
        # max_features 为 sqrt 时，每棵树每次分裂只考虑 sqrt(特征数) 个特征，增加多样性
        mf = max(1, int(np.sqrt(d))) if self.max_features == "sqrt" else (self.max_features or d)
        self.trees = []
        for i in range(self.n_estimators):
            # Bootstrap：有放回抽样，每棵树看不同的训练子集
            boot_idx = rng.choice(n, n, replace=True)
            tree = MyDecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=mf,
                random_state=rng.randint(0, 1e9)
            )
            tree.fit(X[boot_idx], y[boot_idx])
            self.trees.append(tree)
            if (i+1) % 5 == 0:
                print(f"  自编RF: {i+1}/{self.n_estimators} 棵树")
        return self

    def predict(self, X):
        # 森林预测 = 所有树预测值的平均（回归任务）
        preds = np.array([t.predict(X) for t in self.trees])
        return preds.mean(axis=0)


# ==========================================================
# 4. 自编 vs sklearn 对比
# ==========================================================
# 先训练自编森林并计时，参数和后面的 sklearn 完全一致（30棵、深度10、sqrt特征）
print("\n===== 自编 RF 训练 =====")
t0 = time.time()
my_rf = MyRandomForestRegressor(
    n_estimators=30, max_depth=10, max_features="sqrt",
    min_samples_split=20, min_samples_leaf=10, random_state=42
)
my_rf.fit(X_train_s, y_train_res)
t_my = time.time() - t0
pred_res_my = my_rf.predict(X_test_s)
pred_temp_my = tbase_test + pred_res_my  # 残差加回物理基线得到最终气温
print(f"自编RF耗时: {t_my:.1f}s")

# 再用相同数据、相同参数训练 sklearn 的 RF
print("\n===== sklearn RF 训练 =====")
t0 = time.time()
sk_rf = RandomForestRegressor(
    n_estimators=30, max_depth=10, max_features="sqrt",
    min_samples_split=20, min_samples_leaf=10,
    random_state=42, n_jobs=-1
)
sk_rf.fit(X_train_s, y_train_res)
t_sk = time.time() - t0
pred_res_sk = sk_rf.predict(X_test_s)
pred_temp_sk = tbase_test + pred_res_sk
print(f"sklearn RF耗时: {t_sk:.2f}s")

# 统一评估函数：回归任务用 MAE、RMSE、R²
def metrics(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{name}: MAE={mae:.4f}℃, RMSE={rmse:.4f}℃, R²={r2:.4f}")
    return {"方法": name, "MAE": mae, "RMSE": rmse, "R2": r2}

# 分别看残差目标和最终气温的指标
# 残差 R² 会偏低甚至负，是因为残差本身方差小、包含随机成分；
# 最终气温 R²≈0.90 主要是物理基线贡献的，两者口径不同，报告里要写清楚。
print("\n===== 残差目标对比 =====")
r1 = metrics(y_test_res, pred_res_my, "自编RF(残差)")
r2 = metrics(y_test_res, pred_res_sk, "sklearn RF(残差)")
print("\n===== 最终气温对比 =====")
r3 = metrics(y_test_temp, pred_temp_my, "自编RF(气温)")
r4 = metrics(y_test_temp, pred_temp_sk, "sklearn RF(气温)")

comp = pd.DataFrame([r1, r2, r3, r4])
comp["训练耗时(s)"] = [t_my, t_sk, t_my, t_sk]
comp.to_csv(os.path.join(out_dir, "stage4_my_vs_sklearn.csv"),
            index=False, encoding="utf-8-sig")
print("\n", comp.to_string(index=False))

# ==========================================================
# 5. 超参消融：max_depth / n_estimators（sklearn，全量测试）
# ==========================================================
# 老师要求分析不同参数下表现，还要从偏差-方差解释。
# 我就把 max_depth 从 4 到 12 扫一遍，看 MAE 和 R² 怎么变。
# 预期是太浅欠拟合，太深过拟合，中间有个最优点。
print("\n===== 超参消融（sklearn RF，训练同6万，测试同2万） =====")
ablation_rows = []
for depth in [4, 6, 8, 10, 12]:
    m = RandomForestRegressor(
        n_estimators=50, max_depth=depth, max_features="sqrt",
        random_state=42, n_jobs=-1
    )
    m.fit(X_train_s, y_train_res)
    pred = tbase_test + m.predict(X_test_s)
    mae = mean_absolute_error(y_test_temp, pred)
    r2 = r2_score(y_test_temp, pred)
    ablation_rows.append({"max_depth": depth, "MAE": mae, "R2": r2})
    print(f"max_depth={depth}: MAE={mae:.4f}, R²={r2:.4f}")

ablation_df = pd.DataFrame(ablation_rows)
ablation_df.to_csv(os.path.join(out_dir, "stage4_depth_ablation.csv"),
                   index=False, encoding="utf-8-sig")

# 双纵轴画消融：左轴 MAE，右轴 R²
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(ablation_df["max_depth"], ablation_df["MAE"], "o-", label="MAE")
ax.set_xlabel("max_depth")
ax.set_ylabel("MAE (℃)")
ax.set_title("随机森林 max_depth 消融（偏差-方差）")
ax.grid(alpha=0.3)
ax2 = ax.twinx()
ax2.plot(ablation_df["max_depth"], ablation_df["R2"], "s--", color="tab:orange", label="R²")
ax2.set_ylabel("R²")
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "stage4_depth_ablation.png"), dpi=180, bbox_inches="tight")
plt.show()

# ==========================================================
# 6. 预测散点图
# ==========================================================
# 我想直观看看预测和真实是否贴在对角线上，所以画散点+1:1参考线。
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, y_pred, title in [
    (axes[0], pred_temp_my, "自编RF 预测 vs 真值"),
    (axes[1], pred_temp_sk, "sklearn RF 预测 vs 真值")
]:
    ax.scatter(y_test_temp, y_pred, s=3, alpha=0.25)
    lim = [min(y_test_temp.min(), y_pred.min()), max(y_test_temp.max(), y_pred.max())]
    ax.plot(lim, lim, "r--", linewidth=1.5)
    ax.set_title(title); ax.set_xlabel("真实气温 (℃)"); ax.set_ylabel("预测气温 (℃)")
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, "stage4_my_vs_sklearn_scatter.png"), dpi=180, bbox_inches="tight")
plt.show()

# ==========================================================
# 7. 四组对比柱状图
# ==========================================================
if os.path.exists(comp_csv):
    cdf = pd.read_csv(comp_csv)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    axes[0].bar(cdf["方法"], cdf["MAE"], color=["#b0b0b0", "#7fb3d5", "#f5b041", "#58a55c"])
    axes[0].set_title("MAE 对比"); axes[0].tick_params(axis="x", rotation=15)
    axes[1].bar(cdf["方法"], cdf["RMSE"], color=["#b0b0b0", "#7fb3d5", "#f5b041", "#58a55c"])
    axes[1].set_title("RMSE 对比"); axes[1].tick_params(axis="x", rotation=15)
    axes[2].bar(cdf["方法"], cdf["R2"], color=["#b0b0b0", "#7fb3d5", "#f5b041", "#58a55c"])
    axes[2].set_title("R² 对比"); axes[2].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "stage4_model_comparison_bar.png"), dpi=180, bbox_inches="tight")
    plt.show()

# ==========================================================
# 8. 4月某时刻残差空间分布图
# ==========================================================
# 选4月中间某个时刻，画 预测-真值 的二维热力图，看残差有没有空间结构。
# 如果大部分在±1.5℃内、局部成片，说明地形局地效应还在。
if os.path.exists(pred_csv):
    p = pd.read_csv(pred_csv)
    p["time"] = pd.to_datetime(p["time"])
    t_sel = p["time"].unique()[12]  # 4月第一个旬中间
    sub = p[p["time"] == t_sel]
    pivot = sub.pivot_table(index="lat", columns="lon", values="pred_main") - \
            sub.pivot_table(index="lat", columns="lon", values="t2m_land")
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(pivot.values, origin="lower", cmap="RdBu_r", aspect="auto",
                   extent=[pivot.columns.min(), pivot.columns.max(),
                           pivot.index.min(), pivot.index.max()],
                   vmin=-3, vmax=3)
    ax.set_title(f"主方法残差空间分布（{t_sel}）")
    ax.set_xlabel("经度"); ax.set_ylabel("纬度")
    plt.colorbar(im, ax=ax, label="预测-真值 (℃)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "stage4_residual_spatial.png"), dpi=180, bbox_inches="tight")
    plt.show()

print("\n✅ 优化阶段4完成")