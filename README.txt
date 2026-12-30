项目：兰州山区气温统计降尺度
数据：ERA5 0.25° + 30m DEM -> ERA5-Land 0.1°（2025年1-4月）

运行顺序：
1. 跑 code/1+2.py（预处理）
2. 跑 code/3a.py(物理基线、四组对比、特征重要性)
3. 跑 code/3b.py（学习曲线）
4. 跑 code/4.py（自编算法对比、消融、补充图）

结果文件在 data/processed/，图在 data/fig/。

主结果（4月测试集）：
纯插值 MAE 1.795 R2 0.876
物理基线 MAE 1.594 R2 0.906
直接RF MAE 1.293 R2 0.935
主方法(基线+残差RF) MAE 1.122 R2 0.950

环境：Python + numpy pandas xarray netCDF4 scikit-learn matplotlib
数据来源：CDS（ERA5 / ERA5-Land）、Copernicus DEM 30m