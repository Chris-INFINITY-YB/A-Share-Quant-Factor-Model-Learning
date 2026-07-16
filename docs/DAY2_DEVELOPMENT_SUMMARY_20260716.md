# Day 2 开发总结：数据恢复、因果时间序列特征与研究展示

## 1. 总体结论

Day 2 已完成从损坏数据处置、真实历史数据回填、输入质量门禁，到量价特征、统计诊断、严格样本外波动率、单边趋势估计、全特征防未来审计和研究展示 Notebook 的完整闭环。

最终状态：

| 项目 | 结果 |
|---|---|
| 标的 | 588170 |
| 数据范围 | 2025-04-08 至 2026-07-14 |
| 交易日 | 308 |
| 最终生产特征 | 30 |
| 自动化测试 | 55 passed |
| 最终因果审计 | passed |
| Notebook | 15/15 代码单元格执行成功，0 error |
| Git HEAD | `fccae5193d8dfa546dd5f967a673aa663ea881ab` |
| Git Commit | Day 2 期间未创建 |
| Processed 数据 | 未生成 |

Day 2 的核心成果不是交易策略或收益预测模型，而是一套可复用、可审计、严格限制未来信息使用的时间序列研究输入流程。

## 2. 阶段完成情况

### A1：修复前留痕与安全备份

完成内容：

- 检查并记录 Git 分支、HEAD、工作区状态和未提交文件。
- 记录 Python、Pandas、PyArrow、操作系统和 Parquet 相关依赖版本。
- 对原 `data/curated/` 中 6 个不可读 Parquet 文件逐一记录路径、大小、修改时间和 SHA-256。
- 使用 PyArrow 和 Pandas 实际复现读取异常。
- 只读审计 ETF 588170、标的指数 950125 和市场指数 000300 的 Raw 数据。
- 确认原 588170 Raw/HFQ 快照只有上市首日 2025-04-08 一行。
- 将损坏 Curated 完整移动至 `data/archive/curated_corrupt_20260715/`，未删除历史文件。
- 创建新的空 `data/curated/`，为真实回填做准备。

审计记录：

- [`curated_repair_precheck_20260715.json`](../data/reports/curated_repair_precheck_20260715.json)

### A2：全量回填与 Curated 重建

执行真实历史数据回填：

```powershell
python scripts/backfill.py --start 20250408 --end 20260714
```

完成内容：

- 回填 588170 未复权和后复权行情。
- 尝试并保存 ETF NAV、ETF 份额、标的指数 950125、市场指数 000300、市场成交额、利率及其他现有管道数据。
- 重新生成全部 Curated 数据集。
- 验证 PyArrow/Pandas 可读性、schema、日期、symbol、OHLC、成交量和成交额约束。
- 生成 308 行 `daily_dataset.parquet`，覆盖 2025-04-08 至 2026-07-14。
- 950125 与 000300 均获得真实数据，不使用替代指数或伪造值。

当前 Curated：

- 12 个文件。
- 总大小 616,285 字节。
- 最终核对时 12/12 个文件 SHA-256 与 A2 报告一致。

当前 Raw：

- 2,006 个文件。
- 总大小 12,722,903 字节。

回填报告：

- [`backfill_20260715.json`](../data/reports/backfill_20260715.json)

增量流程 `update_daily.py` 因代理 `ProxyError` 未完成兼容性验证。本问题被保留为已知风险，没有在 Day 2 中修改数据源或代理配置。

### A3/A4：真实数据验收与快速失败门禁

新增 [`src/data_validation.py`](../src/data_validation.py)，公开入口：

```python
validate_day2_input()
```

门禁覆盖：

- `daily_dataset.parquet` 和 `etf_daily.parquet` 必须存在。
- PyArrow 与 Pandas 均须成功读取。
- symbol 必须严格为 `{588170}`。
- `trade_date` 必须存在、唯一、升序且不能包含未来日期。
- OHLC、volume、amount 必须满足基础质量约束。
- 历史交易日少于 252 时立即失败。
- 252 至 503 日允许继续，但返回 `short_history_warning=true`。
- `shares_outstanding` 和 northbound 字段作为可选字段记录 warning，不进行补造。

离线测试覆盖损坏 Parquet、错误 symbol、重复日期、未来日期和正常输入。

验证报告：

- [`day2_input_validation_20260715.json`](../data/reports/day2_input_validation_20260715.json)

### B/C1：基础量价与技术指标特征

新增 [`src/features/time_series.py`](../src/features/time_series.py)，公开入口：

```python
build_price_volume_features()
```

生产特征共 26 个：

| 类别 | 特征 |
|---|---|
| 收益率 | 1/5/10/20 日简单收益率、1 日对数收益率 |
| MACD | DIF、DEA、Histogram、价格归一化 Histogram |
| RSI | Wilder RSI14 |
| Bollinger | 中轨、上下轨、带宽、价格位置 |
| ATR | True Range、ATR14、NATR14 |
| 实现波动率 | 20/60 日年化实现波动率 |
| 成交活跃度 | 5/20 日量比、成交额变化、5/20 日换手率均值 |
| 量价关系 | 20 日收益率与成交量变化相关性 |

关键设计：

- 价格类指标使用后复权 `hfq_*` 数据。
- volume、amount、turnover 使用原始业务字段。
- 所有窗口预热缺失值原样保留，不进行前向或后向填充。
- 特征在 T 日 `16:00 Asia/Shanghai` 可用，最早用于 T+1 决策。
- 模块不会修改输入 DataFrame。

验证报告：

- [`time_series_features_c1_validation_20260715.json`](../data/reports/time_series_features_c1_validation_20260715.json)

### D：ADF 与严格样本外 GARCH(1,1)

新增 [`src/features/statistics.py`](../src/features/statistics.py)，主要入口：

```python
run_adf_diagnostics()
forecast_garch_volatility()
compare_volatility_methods()
```

#### ADF 诊断

覆盖 6 个序列：

| 序列 | p-value | 5% 水平结论 |
|---|---:|---|
| `hfq_close` | 0.999069 | 不能拒绝原假设 |
| `log(hfq_close)` | 0.993651 | 不能拒绝原假设 |
| `log_return_1d` | 0.00000590 | 拒绝原假设 |
| `log(amount)` | 0.933901 | 不能拒绝原假设 |
| 差分 `log(amount)` | 4.14e-23 | 拒绝原假设 |
| 20 日实现波动率 | 0.962324 | 不能拒绝原假设 |

ADF 原假设统一为“存在单位根”。输出使用“拒绝原假设”或“不能拒绝原假设”，不作超出检验定义的确定性判断。空、常数和过短序列会返回明确错误。

#### GARCH(1,1)

实现约束：

- 使用百分比形式的对数收益率拟合。
- 至少需要 252 个有效历史收益。
- 预测语义为严格 `T+1 | T`。
- 每个预测原点只能使用 T 日及以前数据。
- 每 20 个交易日重新估计一次，其余日期递推条件方差。
- 参数满足 `omega > 0`、`alpha >= 0`、`beta >= 0`、`alpha + beta < 1`。
- 输出为小数形式、按 252 日年化的波动率。

当前环境没有安装 `arch`，且 Day 2 禁止自动安装依赖，因此实现使用已有 NumPy/SciPy 的受约束高斯 QMLE；没有修改 NumPy、Pandas 或其他依赖。

真实结果：

| 指标 | 结果 |
|---|---|
| 有效样本外预测 | 56 |
| 首个训练截止日 | 2026-04-22 |
| 首个预测日 | 2026-04-23 |
| 最后训练截止日 | 2026-07-14 |
| 最后预测日 | 2026-07-15 |
| 参数重估次数 | 3 |
| 收敛比例 | 56/56，100% |

同时提供与 20 日实现波动率和 EWMA（decay=0.94）的风险状态比较，不形成投资结论。

验证报告：

- [`statistics_features_d_validation_20260715.json`](../data/reports/statistics_features_d_validation_20260715.json)

### E：单边 Kalman Filter 趋势特征

新增 [`src/features/kalman.py`](../src/features/kalman.py)，公开入口：

```python
build_kalman_trend_features()
```

模型采用局部线性趋势状态空间：

```text
x_t = [level_t, trend_t]

F = [[1, 1],
     [0, 1]]

H = [[1, 0]]
```

输入选择 `log(hfq_close)`，降低固定协方差参数对绝对价格尺度的敏感性。

输出 3 个生产特征：

- `kalman_level`：当前 filtered 对数价格水平。
- `kalman_trend`：每交易日对数价格趋势斜率。
- `kalman_price_deviation`：对数价格相对 filtered level 的偏离。

参数使用固定先验，不进行全样本参数优化。逐日只执行 predict/filter update，没有使用 smoother 或未来观测。

真实 588170 输出 308 行，三个数值特征均无缺失或非有限值。

验证报告：

- [`kalman_features_e_validation_20260715.json`](../data/reports/kalman_features_e_validation_20260715.json)

### F：最终防未来审计与模块整合

新增 [`scripts/audit_day2_features.py`](../scripts/audit_day2_features.py)，稳定内存接口：

```python
build_day2_feature_frame()
```

整合结果：

| 模块 | 生产特征数 |
|---|---:|
| `src.features.time_series` | 26 |
| `src.features.statistics` | 1 |
| `src.features.kalman` | 3 |
| 合计 | 30 |

最终内存表为 33 列：

- 元数据：`trade_date`、`symbol`、`available_at`。
- 生产特征：30 个。

ADF 是全样本诊断，不作为逐日生产特征。GARCH 参数和收敛字段属于审计元数据，不进入最终 Notebook 特征表。

防未来审计包括：

- 修改截点后的价格、成交量、成交额和换手率。
- 比较截点及以前全部 30 个生产特征。
- 精确比较数值、NaN 位置和 `available_at`。
- 合成数据测试与真实数据测试均通过。

源码静态扫描范围：

- `time_series.py`
- `statistics.py`
- `kalman.py`

禁止模式 `shift(-)`、`center=True`、`bfill`、`backfill` 均为零命中。

时间语义审计结果：

- `available_at` 类型为 `datetime64[ns, Asia/Shanghai]`。
- 不包含字符串时间或无时区时间。
- 所有特征均在交易日当天 16:00 可用。
- GARCH `T+1 | T` 预测按训练原点 T 对齐。

最终报告：

- [`day2_feature_inventory_20260715.json`](../data/reports/day2_feature_inventory_20260715.json)
- [`day2_final_feature_audit_20260715.json`](../data/reports/day2_final_feature_audit_20260715.json)

### G：研究展示 Notebook

创建并从项目根目录完整执行：

- [`notebooks/time_series_features.ipynb`](../notebooks/time_series_features.ipynb)

Notebook 共 10 个章节：

1. 研究目标与约束。
2. 加载环境与数据。
3. 样本描述。
4. 技术指标展示。
5. 波动率与风险分析。
6. ADF 诊断。
7. Kalman 趋势。
8. 防未来审计结果。
9. 特征缺失和限制。
10. 今日总结。

执行结果：

- 26 个单元格，其中 15 个代码单元格。
- 执行序号 1–15 连续。
- 15/15 执行成功，0 error。
- 0 个无意义日志流输出。
- 8 个内嵌图表，不保存图片文件。
- 不保存 Parquet、模型或策略结果。
- 最终输出确认 308 行、30 个生产特征、因果审计 passed。

## 3. 最终生产特征接口

后续 Notebook 或研究代码可从项目根目录使用：

```python
from datetime import date

import pandas as pd

from src.data_validation import validate_day2_input
from scripts.audit_day2_features import build_day2_feature_frame

validation = validate_day2_input(as_of_date=date(2026, 7, 16))
daily = pd.read_parquet("data/curated/daily_dataset.parquet")
features = build_day2_feature_frame(daily)
```

接口保证：

- 输出行数与输入交易日一致。
- 输出按交易日升序。
- symbol 严格为 588170。
- 输出包含统一、带时区的 `available_at`。
- 30 个生产特征顺序稳定。
- 不写入 `data/processed/`。

## 4. 测试与质量证据

测试数量从 Day 1 基线 14 个逐步增加：

```text
14 -> 35 -> 42 -> 52 -> 55 passed
```

最终验证：

```powershell
python -m pytest -q
python -m compileall src scripts
git diff --check
```

结果：

- `55 passed`。
- `compileall` 通过。
- `git diff --check` 退出码 0。
- Notebook 从项目根目录完整执行成功。
- Curated 文件哈希未被特征开发和 Notebook 修改。
- Raw 文件数量和总大小保持不变。

新增测试覆盖：

- Day 2 输入快速失败。
- 量价指标边界与窗口预热。
- ADF 正常、常数与短样本。
- GARCH 样本不足、参数边界和未来数据不变性。
- Kalman 常数、上涨、下跌、短序列和未来数据不变性。
- 全部 30 个生产特征的跨模块截断不变性。
- `available_at` 时间语义。
- 禁止因果模式静态扫描。

## 5. 当前已知限制

以下 warning 在 Day 2 中有意保留：

1. `short_history_warning=true`：当前只有 308 个交易日，少于 504 日。
2. `shares_outstanding` 缺失 307/308 行，没有补造或填充。
3. northbound 可选字段在目标区间缺失。
4. `update_daily.py` 因代理 `ProxyError` 未验证增量兼容性。
5. GARCH 只有 56 个严格样本外预测点，只适合作为风险状态方法展示。
6. 当前环境未安装 `arch`；现有 GARCH 使用已安装的 NumPy/SciPy 受约束 QMLE。

这些限制不影响 Day 2 的特征工程和因果审计通过，但必须在后续研究解释中持续披露。

## 6. 本轮明确未执行的事项

Day 2 未执行：

- 策略回测。
- 收益预测模型训练。
- 参数搜索或超参数优化。
- 投资建议生成。
- 全样本平滑结果回填历史。
- Kalman smoother。
- 小波生产特征。
- 未来收益标签生成。
- `data/processed/` 文件写入。
- 图片或模型文件保存。
- Git Commit。

## 7. 建议的后续工作

进入后续阶段前，建议按顺序处理：

1. 人工审查 Day 2 源码、测试、报告和 Notebook，再决定 Git 提交范围。
2. 独立排查 `update_daily.py` 的代理问题，验证增量更新与当前 Curated 的兼容性。
3. 在依赖管理规则明确后，补充直接使用的 statsmodels、SciPy 和 Notebook 展示依赖声明；不要无计划升级 NumPy/Pandas。
4. 随样本增长重新评估 GARCH 和长周期统计结果，尤其是在历史达到 504 个交易日以后。
5. 若进入建模阶段，标签生成必须与特征工程分离，并继续执行时间切分和防未来审计。
6. 保持当前 30 个生产特征接口稳定；任何新增或公式调整都应重新运行全部因果测试。

## 8. 最终文件索引

核心代码：

- [`src/data_validation.py`](../src/data_validation.py)
- [`src/features/time_series.py`](../src/features/time_series.py)
- [`src/features/statistics.py`](../src/features/statistics.py)
- [`src/features/kalman.py`](../src/features/kalman.py)
- [`scripts/audit_day2_features.py`](../scripts/audit_day2_features.py)

核心测试：

- [`tests/test_day2_validation.py`](../tests/test_day2_validation.py)
- [`tests/test_time_series_features.py`](../tests/test_time_series_features.py)
- [`tests/test_statistics_features.py`](../tests/test_statistics_features.py)
- [`tests/test_kalman_features.py`](../tests/test_kalman_features.py)
- [`tests/test_day2_causality.py`](../tests/test_day2_causality.py)

展示层：

- [`notebooks/time_series_features.ipynb`](../notebooks/time_series_features.ipynb)

最终状态：Day 2 开发目标已完成，真实数据、生产特征、因果审计和研究展示均已形成可复查证据链。
