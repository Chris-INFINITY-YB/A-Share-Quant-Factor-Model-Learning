# 588170 单 ETF 量化学习：数据管道与因果时间序列特征

本项目是一个面向量化初学者的 A 股 ETF 日频研究工程。目前已完成：

- Day 1：可追溯数据获取、标准化、时点对齐、质量检查与 Buy & Hold 基准；
- Day 2：量价指标、ADF 平稳性诊断、严格样本外 GARCH 波动率、单边 Kalman 趋势，以及完整的防未来数据审计。

当前阶段只构建研究数据和特征，不包含机器学习训练、择时策略、参数搜索或正式回测。项目仅用于学习与研究，不构成投资建议。

## 当前状态

| 项目 | 当前结果 |
|---|---|
| 研究标的 | `588170` 华夏上证科创板半导体材料设备主题 ETF |
| 数据范围 | `2025-04-08` 至 `2026-07-14` |
| 有效交易日 | 308 |
| Day 1 数据质量 | `pass` |
| Day 2 生产特征 | 30 个 |
| 防未来数据审计 | `passed` |
| 自动化测试 | `55 passed` |
| Notebook | 15/15 代码单元格执行成功，0 error |

Day 2 的研究展示位于 [`notebooks/time_series_features.ipynb`](notebooks/time_series_features.ipynb)，完整开发记录见 [`docs/DAY2_DEVELOPMENT_SUMMARY_20260716.md`](docs/DAY2_DEVELOPMENT_SUMMARY_20260716.md)。

## 固定研究对象

| 项目 | 固定值 |
|---|---|
| ETF | `588170` 华夏上证科创板半导体材料设备主题 ETF |
| 交易所 | 上海证券交易所（SSE） |
| 上市日期 | `2025-04-08` |
| 标的指数 | `950125` 上证科创板半导体材料设备主题指数 |
| 市场状态指数 | `000300` 沪深 300 |
| 研究频率 | 日频 |
| 决策时间 | T 日 16:00，最早 T+1 执行 |

代码、名称、上市日期和标的指数作为一组元数据固定在 [`config/assets.yaml`](config/assets.yaml)。命令行不允许只覆盖 ETF 代码，避免 ETF 与指数元数据错配。

## 项目结构

```text
config/
  assets.yaml                     # 标的、时区、数据陈旧阈值和抓取参数
docs/
  DAY2_DEVELOPMENT_PLAN_20260715.md
  DAY2_DEVELOPMENT_SUMMARY_20260716.md
notebooks/
  time_series_features.ipynb      # Day 2 研究展示
scripts/
  backfill.py                     # 全量历史回填
  update_daily.py                 # 增量更新
  audit_day2_features.py          # 30 特征整合与因果审计
  validate_statistics_features.py
  validate_kalman_features.py
src/
  data/                            # Day 1 数据管道
  data_validation.py              # Day 2 输入门禁
  features/
    time_series.py                # 量价和技术指标
    statistics.py                 # ADF、GARCH、EWMA
    kalman.py                     # 单边 Kalman 趋势
tests/                             # Day 1 与 Day 2 离线测试
data/
  raw/                             # 不可覆盖的原始响应快照
  curated/                         # 标准化和时点对齐后的研究数据
  reports/                         # 质量、验证和因果审计报告
  archive/                         # 已归档的损坏或旧标的数据
```

Raw、Curated、运行报告和其他研究数据不进入 Git。代码、配置、测试、Notebook 和文档才是仓库提交内容。

## Day 1：数据管道

AKShare 是项目的唯一网络边界。每个成功响应均保存为不可覆盖的 Parquet 快照和同名 JSON 元数据，记录接口、参数、AKShare 版本、UTC 抓取时间、行数和 SHA-256。空响应不会保存为成功快照。

当前接入：

- ETF 未复权与后复权 OHLCV、成交额、换手率和涨跌幅；
- ETF NAV、份额和公司行动；
- 标的指数 `950125` 与市场指数 `000300`；
- 沪深两市成交额、SHIBOR 隔夜和可选北向资金。

主要 Curated 产物：

```text
data/curated/etf_daily.parquet
data/curated/etf_nav.parquet
data/curated/etf_shares.parquet
data/curated/corporate_actions.parquet
data/curated/benchmark_daily.parquet
data/curated/market_index_daily.parquet
data/curated/market_turnover.parquet
data/curated/northbound_flow.parquet
data/curated/interest_rate.parquet
data/curated/exogenous_daily.parquet
data/curated/daily_dataset.parquet
data/curated/buy_hold_benchmark.parquet
```

`daily_dataset.parquet` 以 ETF 实际交易日为主索引。折溢价严格使用：

```text
premium_rate_raw = raw_close / 已公布且可用的 NAV - 1
```

后复权价格不用于折溢价计算。

### 策略时钟

```text
T 日 15:00 收盘
→ 行情和收盘后统计在各自 available_at 后进入数据集
→ T 日 16:00 生成特征或信号
→ 最早在 T+1 交易日执行
```

NAV、ETF 份额和 SHIBOR 只按 `available_at <= decision_time` 向后查找，并保留观察日、可用时间和 `age_days`。超过最大陈旧天数后重新置为缺失。

禁止后向填充、未来日期、用 0 代替未知值或使用全样本均值填充。

## Day 2：时间序列特征

稳定入口：

```python
from scripts.audit_day2_features import build_day2_feature_frame

features = build_day2_feature_frame(daily_dataset)
```

输出包含 `trade_date`、`symbol`、带上海时区的 `available_at` 和 30 个生产特征。

### 量价与技术指标：26 个

| 类别 | 特征 |
|---|---|
| 收益率 | 1/5/10/20 日简单收益率、1 日对数收益率 |
| MACD | DIF、DEA、Histogram、价格归一化 Histogram |
| RSI | Wilder RSI14 |
| Bollinger | 20 日中轨、上下轨、带宽和价格位置 |
| ATR | True Range、ATR14、NATR14 |
| 实现波动率 | 20/60 日年化实现波动率 |
| 成交活跃度 | 5/20 日量比、成交额变化、5/20 日换手率均值 |
| 量价关系 | 20 日收益率与成交量变化相关性 |

价格类指标使用后复权 `hfq_*` 字段，成交量、成交额和换手率使用原始业务字段。窗口预热期保持缺失，不通过填充伪造历史。

### ADF 平稳性诊断

[`src/features/statistics.py`](src/features/statistics.py) 对价格、对数价格、对数收益率、成交额及其差分和实现波动率提供 ADF 诊断。

ADF 原假设统一为“存在单位根”。结果使用“拒绝原假设”或“不能拒绝原假设”表达。ADF 属于研究诊断，不进入逐日生产特征表。

当前样本中，对数收益率和差分后的对数成交额在 5% 水平拒绝单位根原假设；价格水平、对数价格、对数成交额水平和 20 日实现波动率不能拒绝。

### GARCH(1,1)：1 个生产特征

`garch_volatility_forecast` 是按预测原点 T 对齐的严格 `T+1 | T` 年化波动率预测：

- 使用百分数形式的对数收益率；
- 至少需要 252 个历史收益率；
- 每 20 个交易日重新估计参数，其余日期递推；
- 约束 `omega > 0`、`alpha >= 0`、`beta >= 0`、`alpha + beta < 1`；
- 当前真实数据产生 56 个有效样本外预测，56/56 收敛。

项目未依赖 `arch` 包。当前实现使用 NumPy/SciPy 的受约束高斯 QMLE，并与 20 日实现波动率及 EWMA（decay=0.94）对比。

### 单边 Kalman：3 个生产特征

[`src/features/kalman.py`](src/features/kalman.py) 对 `log(hfq_close)` 使用局部线性趋势模型，输出：

- `kalman_level`：filtered 对数价格水平；
- `kalman_trend`：每交易日对数价格趋势斜率；
- `kalman_price_deviation`：价格相对 filtered level 的偏离。

参数使用固定先验，每日只执行 predict/filter update，不使用 smoother 或未来观测。全样本双边小波结果没有进入生产特征。

## 防未来数据设计

Day 2 的全部生产特征满足：

```text
feature.available_at <= T 日决策时间
```

最终审计会修改截点之后的 OHLC、成交量、成交额和换手率，然后重新计算全部特征，并精确比较截点及之前的 30 个特征、缺失值位置和 `available_at`。

当前真实数据和合成数据审计均通过。源码还会扫描 `shift(-)`、`center=True`、`bfill` 和 `backfill` 等禁止模式。

## 安装

项目固定使用 Python 3.13.5。Day 1 核心依赖已写入 `requirements.txt`：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Day 2 当前已验证环境还包含以下直接依赖；在它们正式并入锁定文件前，可按验证版本安装：

```powershell
python -m pip install numpy==2.1.3 scipy==1.15.3 statsmodels==0.14.4 matplotlib==3.10.0 seaborn==0.13.2 ipython==8.30.0 nbformat==5.10.4 jupyter
```

## 数据回填与更新

```powershell
# 从上市日回填到当前日期
python scripts/backfill.py

# 固定区间复现当前 Day 2 数据
python scripts/backfill.py --start 20250408 --end 20260714

# 增量更新
python scripts/update_daily.py
```

首次完整回填会逐交易日抓取交易所成交概况和 ETF 份额，耗时明显高于普通单接口下载；Raw 日期缓存支持中断后继续。

## 构建与审计 Day 2 特征

```powershell
python scripts/validate_statistics_features.py
python scripts/validate_kalman_features.py
python scripts/audit_day2_features.py
```

这些命令分别更新统计特征、Kalman 特征、最终特征库存和因果审计报告。默认只在内存中构建最终特征表，不写入 `data/processed/`。

代码调用示例：

```python
from datetime import date

import pandas as pd

from scripts.audit_day2_features import build_day2_feature_frame
from src.data_validation import validate_day2_input

validation = validate_day2_input(as_of_date=date.today())
daily = pd.read_parquet("data/curated/daily_dataset.parquet")
features = build_day2_feature_frame(daily)

print(validation["validation_result"])
print(features.shape)  # 当前为 (308, 33)：3 个元数据列 + 30 个特征
```

## 运行 Notebook

从项目根目录运行：

```powershell
jupyter notebook notebooks/time_series_features.ipynb
```

非交互执行：

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/time_series_features.ipynb
```

Notebook 包含技术指标、ADF、实现波动率/EWMA/GARCH、Kalman 趋势、缺失率与因果审计展示；当前版本包含 8 个内嵌图表。

## 测试与质量报告

离线测试不访问网络：

```powershell
python -m pytest -q
python -m compileall src scripts
git diff --check
```

当前结果：`55 passed`。

主要报告位于 `data/reports/`：

```text
data_quality.json
day2_input_validation_20260715.json
time_series_features_c1_validation_20260715.json
statistics_features_d_validation_20260715.json
kalman_features_e_validation_20260715.json
day2_feature_inventory_20260715.json
day2_final_feature_audit_20260715.json
```

报告属于本地运行产物，不进入 Git；开发总结保留了关键结果。

## Buy & Hold 基准

基准是在样本首个交易日按后复权收盘价买入 588170 并始终持有：

```text
benchmark_daily_return[t] = hfq_close[t] / hfq_close[t-1] - 1
benchmark_nav[t]          = hfq_close[t] / hfq_close[first]
benchmark_drawdown[t]     = benchmark_nav[t] / cummax(benchmark_nav)[t] - 1
```

首日收益率记为 0，净值从 1.0 开始。后续比较策略时必须统一起止日期、初始资金、收益口径、交易成本和缺失日期规则。

## 已知限制

1. 588170 仅有 308 个交易日，`short_history_warning=true`，尚不足 504 日，不能代表完整市场周期。
2. `shares_outstanding` 缺失 307/308 行，没有补造或反向填充。
3. 目标区间的北向资金字段全部缺失；它是可选输入，不影响核心价格特征。
4. `update_daily.py` 曾因代理 `ProxyError` 未完成增量兼容性验证，运行前需要确认网络和代理环境。
5. GARCH 只有 56 个严格样本外预测点，适合作为风险状态演示，不足以支持强投资结论。
6. `requirements.txt` 尚未包含全部 Day 2 直接依赖；上文列出了当前验证版本。
7. 份额、北向资金和免费公开接口可能存在缺失、结构变化或发布延迟，异常应进入报告，不能静默删除或伪造。

## 参考资料

- [Day 2 开发总结](docs/DAY2_DEVELOPMENT_SUMMARY_20260716.md)
- [Day 2 开发计划](docs/DAY2_DEVELOPMENT_PLAN_20260715.md)
- [AKShare 公募基金数据](https://akshare.akfamily.xyz/data/fund/fund_public.html)
- [AKShare 指数数据](https://akshare.akfamily.xyz/data/index/index.html)
- [statsmodels ADF](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html)
- [上证科创板半导体材料设备主题指数编制方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/950125_Index_Methodology_cn.pdf)
- [上交所 588170 上市公告](https://www.sse.com.cn/disclosure/announcement/listing/c/c_20250407_10776863.shtml)
