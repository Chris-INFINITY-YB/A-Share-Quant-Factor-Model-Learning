# 2026-07-15 开发计划：数据修复与时间序列特征工程

## 1. 今日决策

今天采用“短修复 + 立即进入 Day 2”的路线，不对 Day 1 做大规模重构：

1. 安全备份损坏的 Curated 数据，重新完成 588170 全量回填。
2. 验收真实数据产物，而不只依赖单元测试。
3. 建立可复用、可测试、严格防未来数据的特征模块。
4. 完成并验证 `notebooks/time_series_features.ipynb`。

当前阻塞事实：

- 6 个 `data/curated/*.parquet` 均无法被当前 PyArrow 19.0.0 正常读取。
- 588170 的现有 Raw 行情只有上市首日 `2025-04-08` 的 1 行。
- 当前代码测试为 `14 passed`，说明代码基础稳定，但真实数据尚未验收。
- 588170 历史约 300 个交易日，技术指标可以开展，但 GARCH、ADF 结论必须标注短样本限制。

## 2. 今日目标与非目标

### 目标

- [ ] 获得可读、标的一致、日期完整的 588170 Curated 数据。
- [ ] 保留 Raw 快照和损坏文件用于追溯，不直接删除。
- [ ] 增加 Day 2 输入数据的快速失败检查。
- [ ] 实现 MACD、RSI、Bollinger Bands、ATR 和基础收益率/波动率特征。
- [ ] 完成 ADF 诊断、样本外 GARCH 一步预测和单边 Kalman 趋势。
- [ ] 增加防未来数据、数值边界和预热期测试。
- [ ] 完成可从头运行的 `time_series_features.ipynb`。

### 非目标

- 不重写已通过测试的 Day 1 管道。
- 不进行机器学习训练、参数搜索或策略回测。
- 不把全样本 ADF p-value 当成每日预测因子。
- 不用全样本 GARCH 条件波动率回填历史特征。
- 不把全样本双边小波平滑结果用于预测。
- 不因为短历史更换用户指定的 588170。

## 3. 阶段 A：修复 Day 1 数据产物（P0）

预计用时：45–90 分钟；网络接口较慢时允许延长。

### A1. 修复前留痕

- [ ] 确认 Git 工作区，避免覆盖用户未提交的修改。
- [ ] 记录损坏文件、大小、读取异常和环境版本。
- [ ] 将 `data/curated/` 整体移动到 `data/archive/curated_corrupt_20260715/`。
- [ ] 只移动、不删除；保留 `data/raw/` 中新旧标的快照。

### A2. 全量回填

先固定回填到最近一个完整结束的交易日，避免当日行情未完整：

```powershell
python scripts/backfill.py --start 20250408 --end 20260714
```

- [ ] 回填 ETF 未复权和后复权 OHLCV。
- [ ] 回填 ETF NAV、标的指数 950125 和市场指数 000300。
- [ ] 按现有容错规则处理成交额、SHIBOR、份额和公司行动。
- [ ] 北向资金保持可选，失败不得阻断核心行情。
- [ ] 接口中断时保留成功快照，利用日期缓存继续执行。

完成后运行增量更新：

```powershell
python scripts/update_daily.py
```

### A3. 数据验收门槛

以下条件全部满足后，Day 2 才能读取真实数据：

- [ ] `data/curated/daily_dataset.parquet` 可读。
- [ ] ETF 标的集合严格等于 `{588170}`。
- [ ] 未复权与后复权行情日期集合完全一致。
- [ ] `trade_date` 唯一且严格递增。
- [ ] OHLC 合法，成交量和成交额非负。
- [ ] `future_data_rows == 0`。
- [ ] `data/reports/data_quality.json` 中 `status == "pass"`。
- [ ] `history_trading_days >= 252`。
- [ ] 覆盖 `2025-04-08` 至 `2026-07-14`，或明确记录上游缺失原因。
- [ ] Buy & Hold 净值从 1.0 开始，收益率与后复权价格一致。

`short_history_warning == true` 是预期警告，因为 588170 尚不足 504 个交易日。它不阻止 Day 2，但必须写进 Notebook 的限制说明。

### A4. 小幅代码加固

- [ ] 增加统一的 Day 2 数据加载和前置检查函数。
- [ ] 文件损坏、标的不一致、日期重复、样本不足时快速失败并给出清晰信息。
- [ ] 不自动删除或覆盖异常输入。
- [ ] 为损坏 Parquet 和错误标的各增加一个离线测试。

## 4. 阶段 B：依赖和目录（P0）

预计用时：20–40 分钟。

计划新增：

```text
src/features/__init__.py
src/features/time_series.py
tests/test_time_series_features.py
notebooks/time_series_features.ipynb
data/processed/time_series_features.parquet
```

- [ ] 将直接使用的 NumPy、SciPy、statsmodels、arch、PyWavelets、Matplotlib、Seaborn 和 Notebook 运行依赖加入依赖清单。
- [ ] 先在 Python 3.13.5 / Windows 上安装和导入验证，再固定确切版本。
- [ ] 不引入 TA-Lib；经典指标用 Pandas/NumPy 实现，便于学习和审计。
- [ ] GARCH 依赖不可用时明确跳过实验或报错，不生成伪结果。
- [ ] `data/processed/` 产物不提交 Git。

## 5. 阶段 C：量价特征（P0）

预计用时：2–2.5 小时。

### 输入口径

- 收益率和价格指标使用后复权 OHLC，保持价格连续。
- 成交量、成交额、换手率和折溢价使用原始业务口径。
- T 日收盘数据在 T 日 16:00 生成特征，最早用于 T+1 交易。
- 预热期保留 `NaN`，不反向填充，不使用全样本均值填充。

### 特征清单

| 类别 | 参数 | 输出重点 |
|---|---:|---|
| 收益率 | 1/5/10/20 日 | 简单收益率、1 日对数收益率 |
| MACD | 12/26/9 | DIF、DEA、柱体、价格归一化柱体 |
| RSI | 14 日 | `rsi_14`，范围 0–100 |
| Bollinger | 20 日、2 倍标准差 | 中轨、上下轨、带宽、价格位置 |
| ATR | 14 日 | `atr_14`、`natr_14 = atr / close` |
| 实现波动率 | 20/60 日 | 年化滚动波动率 |
| 成交活跃度 | 5/20 日 | 量比、成交额变化、换手率均值 |
| 量价关系 | 20 日 | 收益率与成交量变化滚动相关 |

### 代码要求

- [ ] 输入按日期排序并验证唯一性。
- [ ] 禁止 `iterrows()` 和逐行 Pandas 循环。
- [ ] 公开函数带类型标注、参数校验和简洁金融解释。
- [ ] 返回结果保留 `trade_date`、`symbol` 和特征可用时点。
- [ ] 特征模块不创建未来收益标签；标签由后续建模阶段独立生成。

## 6. 阶段 D：计量特征（P1）

预计用时：1.5–2 小时。

### D1. ADF 诊断

分别检验：后复权收盘价、对数价格、对数收益率、对数成交额及其差分、实现波动率。

- [ ] 报告 statistic、p-value、used lag、样本数和临界值。
- [ ] 明确原假设是“存在单位根”。
- [ ] ADF 用于决定变换方式，不把全样本结果当成每日因子。
- [ ] 使用“拒绝/不能拒绝原假设”，不使用“证明平稳/不平稳”。

### D2. GARCH(1,1)

- [ ] 使用百分数形式的对数收益率拟合。
- [ ] 至少有 252 个历史观测后才产生预测。
- [ ] 生成 `T+1 | T` 的一步向前波动率并按目标日期对齐。
- [ ] 每个预测原点只使用该日及之前的数据。
- [ ] 可每 20 个交易日重新估计参数，其余日期递推以控制耗时。
- [ ] 记录收敛状态、`omega/alpha/beta` 和 `alpha + beta`。
- [ ] 与 20 日实现波动率和 EWMA 波动率比较。
- [ ] 拟合失败或参数无效时保留缺失值并记录原因。

回填后预计只有约 40–70 个严格样本外预测点，因此 GARCH 定位为方法演示和风险状态特征，不据此形成强投资结论。

## 7. 阶段 E：降噪（P1）

预计用时：1–1.5 小时。

### 主方案：单边 Kalman Filter

- [ ] 只使用当前和历史观测的 filtered state。
- [ ] 禁止将使用未来观测的 smoothed state 作为预测特征。
- [ ] 参数采用固定先验，或只在初始训练窗口估计。
- [ ] 输出趋势、价格相对趋势偏离和趋势斜率。
- [ ] 修改未来数据时，历史 Kalman 特征必须不变。

### 小波对照

- [ ] 小波只用于频率成分解释和图表对照。
- [ ] 全样本小波重构标记为非因果，不进入最终预测特征表。
- [ ] 若未来要入模，另行实现仅使用历史数据的滚动小波版本。

## 8. 阶段 F：测试和防未来审计（P0）

预计用时：1–1.5 小时。

- [ ] RSI 有效值位于 0–100。
- [ ] Bollinger 上轨不低于下轨，带宽非负。
- [ ] ATR/NATR 非负。
- [ ] 窗口不足时保留缺失值。
- [ ] 重复日期必须拒绝。
- [ ] 非正价格和非法 OHLC 明确报错。
- [ ] GARCH 样本不足时不拟合。
- [ ] ADF 对常数或过短序列给出可解释错误。

核心防未来数据测试：

1. 用固定 OHLCV 数据计算全部特征。
2. 只修改截点 T 之后的价格和成交量。
3. 再次计算全部特征。
4. 断言 T 日及之前的全部生产特征完全相同。

该测试覆盖技术指标、GARCH 预测和 Kalman 趋势。全样本小波对照列不得混入生产特征。

完整验证：

```powershell
python -m pytest -q
python -m compileall src scripts
git diff --check
```

## 9. Notebook 结构（P0）

预计用时：1.5–2 小时。

`notebooks/time_series_features.ipynb` 按以下顺序组织：

1. 研究目标、策略时钟和防未来约束。
2. 加载并验证 588170 数据。
3. 样本范围、缺失值和短历史说明。
4. 收益率及量价数据探索。
5. MACD、RSI、Bollinger、ATR 图表。
6. ADF 对价格、对数价格和差分序列的对比。
7. 实现波动率、EWMA 和样本外 GARCH 对比。
8. 单边 Kalman 趋势与全样本小波对照。
9. 特征缺失率、相关性和预热期汇总。
10. 防未来数据检查结果。
11. 今日结论、限制和 Day 3 接口。

Notebook 必须满足：

- [ ] 从项目根目录启动时可顺序执行全部单元格。
- [ ] 不复制核心特征公式实现。
- [ ] 固定随机种子，隐藏无意义优化日志。
- [ ] 保留关键图表和结论，不提交大型调试输出。
- [ ] 生成 `data/processed/time_series_features.parquet`。
- [ ] 最终特征表不含全样本双边降噪列和未来收益标签。

## 10. 建议时间表

| 时间块 | 任务 | 产出 |
|---|---|---|
| 09:00–10:30 | Curated 备份、回填和质量验收 | 可用的 588170 数据 |
| 10:30–11:00 | 依赖与目录 | 可复现环境 |
| 11:00–13:00 | 技术指标模块 | `time_series.py` 初版 |
| 14:00–15:00 | 单元测试、防未来测试 | 测试通过 |
| 15:00–16:30 | ADF、GARCH、Kalman | 计量与降噪特征 |
| 16:30–18:00 | Notebook 和结论 | `time_series_features.ipynb` |
| 18:00–18:30 | 全量验证和文档更新 | 可提交状态 |

网络回填较慢时，可先用合成数据开发特征与测试，但真实 Notebook 验收必须等待阶段 A 完成。

## 11. Git 提交安排

建议拆成三个可审查提交：

1. `fix: rebuild and validate 588170 curated inputs`
2. `feat: add causal time-series feature engineering`
3. `docs: add Day 2 time-series feature notebook`

提交前确认：

- [ ] Git 中没有 Raw、Curated、Processed 数据。
- [ ] 没有凭据、响应日志或临时文件。
- [ ] 全部测试通过。
- [ ] Notebook 路径从项目根目录稳定解析。
- [ ] Notebook 披露短样本和方法限制。

## 12. 完成定义（Definition of Done）

- [ ] 588170 真实数据通过阶段 A 的全部门槛。
- [ ] 技术指标、ADF、GARCH、Kalman 有可复用实现或清晰诊断接口。
- [ ] 生产特征满足 `feature.available_at <= decision_time`。
- [ ] 防未来数据不变性测试通过。
- [ ] 项目测试和 `git diff --check` 通过。
- [ ] `notebooks/time_series_features.ipynb` 可从头运行。
- [ ] Notebook、源码、测试和依赖清单纳入 Git，数据文件不纳入 Git。

## 13. 参考资料

- statsmodels ADF：<https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html>
- arch 波动率预测：<https://bashtage.github.io/arch/univariate/forecasting.html>
- PyWavelets DWT：<https://pywavelets.readthedocs.io/en/latest/ref/dwt-discrete-wavelet-transform.html>
- PyWavelets 阈值降噪：<https://pywavelets.readthedocs.io/en/latest/ref/thresholding-functions.html>

