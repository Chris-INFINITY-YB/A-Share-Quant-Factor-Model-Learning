# Day 1：588170 单 ETF 数据管道与 Buy & Hold 基准

本仓库只实现日频数据获取、标准化、时点对齐、质量检查和基准构建，不包含因子工程、机器学习、择时或参数调优。

## 今日完成（2026-07-13）

- 将研究标的统一为 `588170`，同步固定基金名称、上交所上市日期 `2025-04-08` 和标的指数 `950125`，避免 ETF 代码与指数元数据错配。
- 在原有 `src/data/pipeline.py` 上完成扩展，保持单一管道入口，没有遗留职责重叠的第二套实现。
- 完成 ETF 未复权/后复权行情、NAV、份额、公司行动、标的指数、沪深 300、沪深两市成交额、SHIBOR 和可选北向资金的数据接入。
- 以 ETF 实际交易日作为主索引；NAV、份额和利率严格按 `available_at <= decision_time` 对齐，并对过期数据设置最大陈旧天数。
- 新增外生变量数据集、日频主数据集和 Buy & Hold 基准，基准收益与后复权价格保持一致并从净值 1.0 开始。
- 扩展数据质量报告，覆盖唯一键、日期顺序、OHLC、非负成交数据、缺失率、连续缺失、未来数据、陈旧程度和基准一致性。
- 完成首次回填与增量更新脚本；增量更新重叠最后一个已存日期，避免周末和节假日产生空区间请求。
- 固定 Python、Pandas、PyArrow 和 AKShare 版本，并确保历史数据、Curated 文件和运行报告不进入 Git。

验证结果：

- `python -m pytest -q`：`14 passed`；
- Python 编译检查通过；
- `git diff --check` 通过；
- AKShare 真实接口已确认 `588170` 首个交易日的未复权与后复权行情可以返回。

当前限制：仓库本地已有的 `data/curated/etf_daily.parquet` 来自旧标的且文件已损坏。管道会在发起网络请求前主动阻止混用。正式全量回填前应先备份并移走旧的 `data/curated/`；现有 Raw 快照可以继续保留用于追溯。

## 固定研究对象

| 项目 | 固定值 |
|---|---|
| ETF | `588170` 华夏上证科创板半导体材料设备主题 ETF |
| 交易所 | 上海证券交易所（SSE） |
| 上市日期 | `2025-04-08` |
| 标的指数 | `950125` 上证科创板半导体材料设备主题指数 |
| 市场状态指数 | `000300` 沪深 300 |
| 研究频率 | 日频 |

代码、名称、上市日期和标的指数作为一组元数据固定在 `config/assets.yaml`。命令行不允许用另一个代码覆盖这组元数据，从而杜绝过去 `588000/588080` 混用的问题。

`588170` 是用户指定标的，但它在 2025 年才上市，历史长度明显短于成熟宽基 ETF。质量报告会输出 `history_trading_days` 和 `short_history_warning`；这项选择适合当前主题研究，但不满足“长周期、多市场状态覆盖”的理想条件。正式投资判断还应定期核对规模、成交额、换手率、做市安排、折溢价、跟踪误差和清盘风险。基金上市信息见[上交所公告](https://www.sse.com.cn/disclosure/announcement/listing/c/c_20250407_10776863.shtml)，指数定义见[中证指数编制方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/950125_Index_Methodology_cn.pdf)，基金费率和公告以[华夏基金产品页](https://www.chinaamc.com/product/publishGgList.do?fundcode=588170)的最新披露为准。

## 策略时钟与防未来函数

统一时钟为：

```text
T 日 15:00 收盘
→ 行情和收盘后统计在各自 available_at 后进入数据集
→ T 日 16:00 生成信号
→ 最早在 T+1 交易日执行
```

ETF、指数和两市成交额只按同一交易日连接，缺失时不前向填充。NAV、ETF 份额和 SHIBOR 只能按 `available_at <= decision_time` 向后查找，并同时保留观察日、可用时间和 `age_days`。超过配置中的最大陈旧天数后，数值重新置为缺失。全流程禁止后向填充、未来日期、用 0 代替未知值和全样本均值填充。

保守可用时间口径：

- ETF/指数日线：观察日 15:30（上海时间）；
- 两市成交额、北向资金：观察日 16:00；
- SHIBOR：配置的观察日 12:00；
- T 日 NAV 和 ETF 份额：T+1 日 09:00。

## 数据来源与分层

AKShare 是唯一网络边界。每个成功响应都在 `data/raw/` 下保存不可覆盖的 Parquet 快照和同名 JSON 元数据，包含接口、参数、AKShare 版本、UTC 抓取时间、行数和 SHA-256。空响应不会伪装成成功文件。

主要 Raw 目录：

```text
data/raw/etf_daily/
data/raw/etf_nav/
data/raw/benchmark_daily/
data/raw/market_turnover/
data/raw/northbound_flow/
data/raw/interest_rate/
```

主要 Curated 文件：

```text
data/curated/etf_daily.parquet             # raw/hfq 两套 OHLCV、成交额、换手率、涨跌幅
data/curated/etf_nav.parquet
data/curated/etf_shares.parquet
data/curated/corporate_actions.parquet
data/curated/benchmark_daily.parquet       # 950125
data/curated/market_index_daily.parquet    # 000300
data/curated/market_turnover.parquet       # 沪深两市股票成交额及合计
data/curated/northbound_flow.parquet       # 可选源
data/curated/interest_rate.parquet         # SHIBOR 隔夜
data/curated/exogenous_daily.parquet
data/curated/daily_dataset.parquet
data/curated/buy_hold_benchmark.parquet
data/reports/data_quality.json
data/reports/failed_requests.json
```

`daily_dataset.parquet` 以 ETF 自身实际交易日为主索引。折溢价严格使用 `raw_close / 已公布 NAV - 1`，绝不使用复权价格。外生接口相互隔离：市场指数、两市成交额、北向资金或利率失败时记录原因并继续完成其他数据；北向资金本身是可选项。

## Buy & Hold 定义

主基准是在样本首个可交易日按后复权收盘价买入 `588170`，以后始终持有，不择时、不调仓。首日净值归一化为 1.0：

```text
benchmark_daily_return[t] = hfq_close[t] / hfq_close[t-1] - 1
benchmark_nav[t]          = hfq_close[t] / hfq_close[first]
benchmark_drawdown[t]     = benchmark_nav[t] / cummax(benchmark_nav)[t] - 1
```

首日 `benchmark_daily_return` 记为 0。Day 1 的基准交易成本固定为 0 bps；以后比较策略时必须使用相同起止日期、初始资金、总收益口径、交易成本和缺失日期规则。

质量报告中的 `buy_hold` 展示：

| 指标 | 定义 |
|---|---|
| 累计收益率 | 期末净值减 1 |
| 年化收益率 | 按 252 个交易日对期末净值复合年化 |
| 年化波动率 | 日收益标准差乘 `sqrt(252)` |
| 最大回撤 | `benchmark_drawdown` 的最小值 |

实际数值由每次运行的数据区间决定，写入 `data/reports/data_quality.json`，避免在 Git 中提交会过时的历史结果。

## 安装与运行

版本已固定在 `.python-version` 和 `requirements.txt`：Python 3.13.5、Pandas 2.2.3、PyArrow 19.0.0、AKShare 1.18.38。

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt

# 从上市日回填到今天
python scripts/backfill.py

# 固定结束日，便于复现
python scripts/backfill.py --start 20250408 --end 20260713

# 与最后一个已存交易日重叠一天后增量更新（避免周末/节假日空响应）
python scripts/update_daily.py
```

首次完整回填会逐交易日抓取上交所和深交所成交概况以及 ETF 份额，耗时会高于普通单接口下载；Raw 日期缓存支持中断后继续。

如果仓库曾为 `588080` 或其他 ETF 生成过 `data/curated/`，请先将整个 Curated 目录移到备份位置，再运行 `588170` 回填。管道会在网络请求前拒绝损坏文件或标的代码不一致的 Curated 数据；Raw 按代码和请求时间分区，可继续保留用于追溯。

## 质量检查与测试

`data_quality.json` 至少检查六位代码、唯一键、日期递增、Raw/HFQ 日期一致、OHLC 合法性、成交量/成交额非负、外生变量缺失率和最长连续缺失、未来数据、陈旧天数、短历史提示、Buy & Hold 从 1.0 开始及其收益与后复权价格一致性。异常保留原始数据并进入报告，不静默删除。

离线测试不访问网络：

```powershell
python -m pytest -q
```

Git 忽略 `data/raw/`、`data/curated/` 和运行期报告，只提交代码、配置、测试和文档。

本项目仅用于量化学习与研究，不构成投资建议。
