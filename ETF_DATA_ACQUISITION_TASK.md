# 单标的 ETF 量化学习：数据获取任务说明

## 1. 任务背景

本项目用于个人量化学习，研究对象为单只 A 股 ETF，使用树模型进行中低频多因子择时。

严格来说，本项目不是横截面的“多因子选股”，而是：

> 使用截至交易日 T 已经能够获得的多维信息，预测目标 ETF 在 T+1 或未来 N 个交易日的收益、方向或风险状态，并据此进行单标的仓位管理。

本阶段只建设数据获取与数据质量基础设施，不进行因子工程、模型训练、参数调优或回测策略设计。

---

## 2. 本次任务目标

建立一条可重复运行、支持增量更新、能够追溯原始数据、避免未来函数的数据获取流水线。

最终应能够通过一条命令完成指定 ETF 的历史数据回填：

```powershell
python scripts/backfill.py --symbol <ETF代码> --start <YYYYMMDD> --end <YYYYMMDD>
```

并通过另一条命令完成日常增量更新：

```powershell
python scripts/update_daily.py --symbol <ETF代码>
```

### 2.1 本次必须获取的数据

1. ETF 未复权日线 OHLCV、成交额和换手率。
2. ETF 后复权日线。
3. ETF 历史单位净值和累计净值。
4. ETF 基金份额。
5. ETF 分红、拆分及份额折算事件。
6. 标的指数日线；默认使用上证科创板半导体材料设备主题指数 `950125`。
7. 每批数据的来源、请求参数、抓取时间、版本和质量信息。

### 2.2 暂不纳入本次任务

1. 分钟级长期历史回填。
2. 实盘交易接口。
3. 盘口、逐笔成交、Level-2 数据。
4. 因子计算和特征选择。
5. 标签构建、模型训练和回测。
6. 定时任务、服务器部署和监控告警。

AKShare 的 ETF 一分钟数据通常只覆盖近期约 5 个交易日，且一分钟数据不复权，因此不适合作为长期分钟模型的唯一历史数据源。首版应优先完成日频数据底座。

---

## 3. 数据口径原则

### 3.1 同时保存未复权和后复权行情

不能只保存一套价格。

| 数据口径 | 主要用途 |
|---|---|
| 未复权 OHLC | 模拟真实成交、计算折溢价、识别真实价格跳空、处理分红拆分 |
| 后复权 OHLC | 收益率、动量、均线、波动率和长期财富变化 |
| 前复权 OHLC | 可选，仅用于展示或与行情软件对照 |

前复权历史值可能随着后续除权事件重新变化。为了保持研究结果可复现，本项目以“未复权 + 后复权 + 公司行动事件”为核心数据组合。

### 3.2 折溢价只能使用未复权价格

正式日频折溢价定义为：

```python
premium_rate = raw_close / nav - 1
```

禁止使用以下计算：

```python
premium_rate = qfq_close / nav - 1
premium_rate = hfq_close / nav - 1
```

复权价格不是当日真实可成交价格，与单位净值不处于同一个价格尺度。

### 3.3 区分 NAV 和 IOPV

- `NAV`：基金管理人收盘后计算并披露的正式单位净值。
- `IOPV`：交易时段内的实时参考净值或估值。

日频研究使用正式 NAV；盘中研究使用当时可见的 IOPV。两者不能写入同一个无类型字段，也不能相互替代。

### 3.4 严格记录数据可用时间

正式 NAV 通常在交易日收盘后更新，因此 T 日 NAV 不能用于假设在 T 日收盘价成交的信号。

保守时点规则：

```text
T 日收盘
→ T 日正式 NAV 发布
→ 计算 T 日正式折溢价
→ 最早用于 T+1 日交易
```

所有可能延迟披露的数据应同时记录：

```text
observation_date  数据对应日期
available_at      数据可被策略知道的时间
fetched_at        本项目实际抓取时间
```

### 3.5 原始数据不可静默覆盖

AKShare 是数据访问工具，底层来源及历史结果可能发生变化。每次完整回填或重要更新应保留原始快照，不能直接覆盖后失去追溯能力。

---

## 4. 推荐仓库结构

```text
repo/
├─ config/
│  └─ assets.yaml
├─ data/
│  ├─ raw/
│  │  ├─ etf_daily/
│  │  ├─ etf_nav/
│  │  ├─ etf_shares/
│  │  ├─ benchmark_daily/
│  │  └─ corporate_actions/
│  ├─ curated/
│  │  └─ daily_dataset.parquet
│  └─ reports/
│     └─ data_quality.json
├─ src/
│  └─ data/
│     ├─ fetch_akshare.py
│     ├─ normalize.py
│     ├─ storage.py
│     ├─ validate.py
│     └─ build_dataset.py
├─ scripts/
│  ├─ backfill.py
│  └─ update_daily.py
├─ tests/
│  ├─ test_normalize.py
│  ├─ test_validate.py
│  └─ test_incremental_update.py
├─ requirements.txt
├─ README.md
└─ .gitignore
```

### 4.1 Git 管理规则

建议 `.gitignore` 至少包含：

```gitignore
data/raw/
data/curated/
*.parquet
.env
__pycache__/
.pytest_cache/
```

应提交到 Git：

- 配置文件。
- 数据 Schema。
- 抓取与标准化代码。
- 测试代码。
- 小型测试 fixture。
- 数据质量报告模板。

不应提交到 Git：

- 完整历史行情文件。
- API Cookie、Token 或其他凭证。
- 大型中间数据和模型文件。

---

## 5. 配置文件

`config/assets.yaml` 示例：

```yaml
target:
  symbol: "588170"
  name: "华夏上证科创板半导体材料设备主题ETF"
  exchange: "SSE"
  listing_date: "2025-04-08"
  underlying_index: "950125"
  underlying_index_name: "上证科创板半导体材料设备主题指数"

market_index:
  symbol: "000300"
  name: "沪深300"

data:
  start_date: "<YYYYMMDD>"
  timezone: "Asia/Shanghai"
  raw_format: "parquet"
  curated_format: "parquet"

fetch:
  max_retries: 3
  retry_backoff_seconds: 2
  request_interval_seconds: 1
  request_jitter_seconds: 0.5
```

本项目固定研究 `588170`，其基金合同标的指数为 `950125`；代码、名称、上市日与指数元数据必须成组修改，禁止仅覆盖 ETF 代码。

---

## 6. 依赖建议

首版依赖保持简单：

```text
akshare
pandas
pyarrow
pyyaml
tenacity
pytest
```

建议固定环境版本并记录：

```powershell
python -m pip freeze > requirements-lock.txt
```

每份 Raw 数据的元数据中记录 AKShare 版本，便于定位接口升级造成的字段变化。

---

## 7. 数据接口与抓取方法

以下代码中的 `<ETF代码>`、起止日期均应从配置文件读取，不要在业务代码中硬编码。

### 7.1 ETF 未复权日线

```python
import akshare as ak

raw_daily = ak.fund_etf_hist_em(
    symbol="<ETF代码>",
    period="daily",
    start_date="<YYYYMMDD>",
    end_date="<YYYYMMDD>",
    adjust="",
)
```

保存路径示例：

```text
data/raw/etf_daily/symbol=<ETF代码>/adjust=raw/fetched_at=<时间戳>.parquet
```

### 7.2 ETF 后复权日线

```python
hfq_daily = ak.fund_etf_hist_em(
    symbol="<ETF代码>",
    period="daily",
    start_date="<YYYYMMDD>",
    end_date="<YYYYMMDD>",
    adjust="hfq",
)
```

保存路径示例：

```text
data/raw/etf_daily/symbol=<ETF代码>/adjust=hfq/fetched_at=<时间戳>.parquet
```

### 7.3 ETF 历史净值

```python
nav = ak.fund_etf_fund_info_em(
    fund="<ETF代码>",
    start_date="<YYYYMMDD>",
    end_date="<YYYYMMDD>",
)
```

应保留：

- 净值日期。
- 单位净值。
- 累计净值。
- 日增长率。
- 申购状态。
- 赎回状态。
- 抓取时间。
- 推定或实际可用时间。

### 7.4 基准指数日线

默认上证科创板半导体材料设备主题指数：

```python
benchmark = ak.stock_zh_index_hist_csindex(
    symbol="950125",
    start_date="<YYYYMMDD>",
    end_date="<YYYYMMDD>",
)
```

应保存指数 OHLC、成交量、成交金额、样本数量和滚动市盈率等原始字段。

基准指数的实际行情日期可作为本研究的主交易日历。独立交易日历接口可用于交叉检查，但不应在更新滞后时阻塞数据流水线。

### 7.5 ETF 基金份额

上交所 ETF：

```python
all_sse_etf = ak.fund_etf_scale_sse(date="<YYYYMMDD>")
target = all_sse_etf[all_sse_etf["基金代码"] == "<ETF代码>"]
```

该接口按指定日期返回当日全部上交所 ETF，不应为了多只 ETF 重复请求同一个日期。

历史回填规则：

1. 以基准指数交易日为日期列表。
2. 每个交易日先检查本地日期级缓存。
3. 未缓存时请求当日全部 ETF 份额。
4. 保存完整原始响应，再筛选目标 ETF。
5. 请求间增加限速和随机抖动。
6. 失败日期写入失败清单并支持断点续传。

深交所 ETF 应改用相应深交所接口。深交所历史规模接口存在单次日期范围限制时，应分段回填并分别缓存。

### 7.6 分红、拆分和份额折算

需要获取并统一为以下事件结构：

```text
symbol
event_type
announcement_date
record_date
ex_date
payment_date
cash_per_unit
split_ratio
source
fetched_at
```

AKShare 提供 ETF 分红以及基金拆分相关接口。拆分数据可以使用 `fund_cf_em` 按年份获取，然后筛选目标基金代码。

事件数据的作用：

- 解释未复权价格跳空。
- 校验复权序列。
- 构造或验证总收益。
- 防止把除息或拆分误认为异常价格信号。

---

## 8. Raw 层设计

Raw 层保存数据源原始响应，只做保证文件可写入的最少转换，不进行跨表合并或因子计算。

每个 Raw 文件应附带元数据：

```json
{
  "dataset": "etf_daily",
  "symbol": "<ETF代码>",
  "provider": "akshare",
  "interface": "fund_etf_hist_em",
  "parameters": {
    "period": "daily",
    "adjust": ""
  },
  "akshare_version": "<实际版本>",
  "fetched_at": "<ISO-8601时间>",
  "row_count": 0,
  "checksum": "<SHA256>"
}
```

推荐使用 Parquet 保存表数据，JSON 保存元数据。

Raw 层要求：

1. 文件名包含抓取时间。
2. 同一次请求的数据与元数据能够对应。
3. 不静默覆盖旧快照。
4. 网络失败不能产生伪成功文件。
5. 空表必须标记为失败或需人工复核，不能直接视为成功。

---

## 9. Curated 层字段规范

### 9.1 ETF 日线

```text
symbol              string
trade_date          date
open                float64
high                float64
low                 float64
close               float64
volume              float64
amount              float64
turnover_rate       float64|null
adjustment           string   # raw/hfq/qfq
source               string
fetched_at           datetime
```

### 9.2 ETF 净值

```text
symbol              string
nav_date             date
nav                  float64
accumulated_nav      float64|null
nav_return           float64|null
subscription_status  string|null
redemption_status    string|null
available_at         datetime
source               string
fetched_at           datetime
```

### 9.3 ETF 份额

```text
symbol               string
statistics_date      date
shares_outstanding   float64
unit                 string   # 固定为 share
available_at          datetime|null
source                string
fetched_at            datetime
```

统一将份额换算为“份”，不能混用“份”和“万份”。必须通过接口文档、样例和数量级检查确认单位。

### 9.4 基准指数

```text
benchmark_symbol     string
trade_date           date
open                 float64
high                 float64
low                  float64
close                float64
volume               float64|null
amount               float64|null
constituent_count    float64|null
pe_ttm               float64|null
source               string
fetched_at           datetime
```

### 9.5 百分比规范

Curated 层所有百分比统一存为小数：

```text
AKShare 返回 1.25% → Curated 保存 0.0125
```

列名不得同时混用 `1.25` 和 `0.0125` 两种口径。

---

## 10. 标准化规则

1. 将中文字段映射为稳定英文名。
2. 日期统一为不含时区的交易日期类型。
3. 时间戳统一为带时区的 ISO-8601 时间。
4. ETF 代码保留六位字符串，禁止转为整数。
5. 缺失值统一为 `NaN/None`，禁止用 `0` 代替未知值。
6. 百分比统一换算为小数。
7. 成交量、成交额、指数成交金额和基金份额分别记录单位。
8. 同一数据集按唯一键去重并按日期升序排列。

推荐唯一键：

| 数据集 | 唯一键 |
|---|---|
| ETF 日线 | `symbol + trade_date + adjustment` |
| ETF NAV | `symbol + nav_date` |
| ETF 份额 | `symbol + statistics_date` |
| 指数日线 | `benchmark_symbol + trade_date` |
| 公司行动 | `symbol + event_type + ex_date` |

---

## 11. 数据合并与时点对齐

Curated 数据集以基准指数交易日期为主索引，左连接 ETF 行情、NAV、份额和事件数据。

### 11.1 不允许无条件前向填充

NAV 和份额缺失时不能直接无限期前向填充。应保留原始观测日期和数据年龄：

```text
nav_observation_date
nav_age_days
shares_observation_date
shares_age_days
```

是否允许使用旧值，应在后续因子工程阶段明确规定最大陈旧天数。

### 11.2 正式折溢价基础列

```python
premium_rate_raw = raw_close / nav - 1
```

同时保存：

```text
premium_rate_raw
premium_available_at
```

本阶段只生成基础对齐列，不提前生成滚动因子。

### 11.3 后续训练的时点约束

后续若以 T 日收盘后生成信号、T+1 开盘成交，则训练特征必须满足：

```text
feature.available_at <= T 日决策时刻
```

正式 NAV、份额等收盘后披露字段，必要时使用 `shift(1)`，不得仅凭相同日期直接认为盘中可用。

---

## 12. 抓取稳定性要求

所有 AKShare 请求统一通过包装函数调用，不允许在多个脚本中散落直接请求。

包装函数至少实现：

1. 最大重试次数。
2. 指数退避。
3. 请求间隔和随机抖动。
4. 空响应检测。
5. 字段存在性检查。
6. 成功与失败日志。
7. 日期级断点续传。
8. 请求参数和 AKShare 版本记录。

伪代码：

```python
def fetch_with_retry(fetch_fn, *, dataset, params):
    for attempt in range(max_retries):
        try:
            frame = fetch_fn(**params)
            validate_non_empty(frame)
            validate_required_columns(frame, dataset)
            return frame
        except Exception:
            if attempt == max_retries - 1:
                raise
            sleep(backoff(attempt) + random_jitter())
```

---

## 13. 数据质量检查

### 13.1 通用检查

```python
assert dates.is_unique
assert dates.is_monotonic_increasing
assert symbol.astype(str).str.len().eq(6).all()
```

### 13.2 OHLC 检查

```python
assert (high >= open).all()
assert (high >= close).all()
assert (low <= open).all()
assert (low <= close).all()
assert (high >= low).all()
assert (volume >= 0).all()
assert (amount >= 0).all()
```

### 13.3 NAV 与份额检查

```python
assert (nav > 0).all()
assert (shares_outstanding > 0).all()
```

### 13.4 跨数据集检查

1. 未复权与后复权日线日期集合是否一致。
2. ETF 日期是否为基准指数交易日的子集。
3. NAV 缺失日期数量及连续缺失长度。
4. 份额缺失日期数量及数据陈旧天数。
5. ETF 单日收益极值是否能由分红或拆分事件解释。
6. 折溢价极值是否源于日期错配、单位错误或 NAV 延迟。
7. 最近一个交易日是否成功更新。

异常值应先标记和报告，不能自动删除。极端行情可能是真实数据。

---

## 14. 数据质量报告

每次完整回填和每日更新后生成：

```text
data/reports/data_quality.json
```

示例：

```json
{
  "symbol": "<ETF代码>",
  "benchmark": "950125",
  "start_date": "<YYYY-MM-DD>",
  "end_date": "<YYYY-MM-DD>",
  "raw_daily_rows": 0,
  "hfq_daily_rows": 0,
  "nav_rows": 0,
  "benchmark_rows": 0,
  "shares_rows": 0,
  "duplicate_dates": 0,
  "missing_etf_dates": 0,
  "missing_nav_dates": 0,
  "missing_shares_dates": 0,
  "max_nav_age_days": 0,
  "max_shares_age_days": 0,
  "ohlc_errors": 0,
  "extreme_return_dates": [],
  "extreme_premium_dates": [],
  "generated_at": "<ISO-8601时间>"
}
```

---

## 15. 脚本职责

### 15.1 `scripts/backfill.py`

负责：

1. 读取资产配置。
2. 抓取完整 ETF 未复权和后复权日线。
3. 抓取历史 NAV。
4. 抓取基准指数。
5. 按交易日期回填 ETF 份额。
6. 抓取分红和拆分事件。
7. 保存 Raw 快照及元数据。
8. 构建 Curated 数据。
9. 运行质量检查。
10. 输出失败日期清单和质量报告。

### 15.2 `scripts/update_daily.py`

负责：

1. 找出本地最后成功日期。
2. 只请求缺失区间。
3. 保留新的 Raw 快照。
4. 按唯一键更新 Curated 数据。
5. 不产生重复行。
6. 更新数据质量报告。

### 15.3 幂等要求

相同参数连续运行两次应满足：

- Curated 行数不因重复运行而增加。
- 不产生重复唯一键。
- 已成功缓存的份额日期不再次请求。
- 第二次运行不会改变历史结果，除非明确启用重新抓取。
- 若上游历史数据发生改变，应生成差异报告，而不是静默覆盖。

---

## 16. 测试要求

测试不得依赖实时网络。应保存少量脱敏 fixture，用于验证：

1. 中文字段正确映射为英文列。
2. ETF 代码不会丢失前导零。
3. 百分比正确从百分数转换为小数。
4. 日期排序与去重正确。
5. OHLC 异常能够被检测。
6. 空响应不会被保存为成功。
7. 增量更新不会产生重复数据。
8. NAV 与未复权收盘价正确连接。
9. 折溢价没有错误使用复权价格。
10. 缺失份额保留观测日期和陈旧天数。

---

## 17. 建议执行顺序

### 阶段 A：仓库骨架

1. 建立目录结构。
2. 编写 `assets.yaml`。
3. 安装并锁定依赖。
4. 配置 `.gitignore`。

### 阶段 B：核心行情

1. 获取 ETF 未复权日线。
2. 获取 ETF 后复权日线。
3. 获取上证科创板半导体材料设备主题指数日线。
4. 保存 Raw 文件及元数据。

### 阶段 C：ETF 特有数据

1. 获取历史 NAV。
2. 获取最近一年基金份额，验证接口和单位。
3. 验证通过后继续历史回填。
4. 获取分红和拆分事件。

### 阶段 D：标准化与验证

1. 统一字段、日期、单位和类型。
2. 按唯一键去重。
3. 生成 Curated 数据集。
4. 执行质量检查。
5. 输出质量报告。

### 阶段 E：增量与幂等验证

1. 连续执行两次回填脚本。
2. 确认没有重复数据。
3. 模拟中途失败并验证断点续传。
4. 执行一次日常更新流程。

---

## 18. 本任务验收标准

只有同时满足以下条件，数据获取任务才算完成：

- [ ] ETF 未复权日线成功保存。
- [ ] ETF 后复权日线成功保存。
- [ ] 历史 NAV 成功保存。
- [ ] 上证科创板半导体材料设备主题指数日线成功保存。
- [ ] ETF 份额至少完成最近一年回填，并支持继续断点回填。
- [ ] 分红和拆分事件完成抓取或确认目标 ETF 无相关事件。
- [ ] Raw 数据与元数据能够对应。
- [ ] Curated 字段、日期和单位统一。
- [ ] 正式折溢价使用未复权收盘价计算。
- [ ] NAV 的披露时点得到记录或采用保守规则。
- [ ] 数据质量检查自动执行。
- [ ] 生成机器可读的数据质量报告。
- [ ] 连续运行两次不会产生重复数据。
- [ ] 网络失败支持重试和断点续传。
- [ ] 测试不依赖实时网络。
- [ ] README 记录回填与每日更新命令。

---

## 19. 后续阶段接口

完成本任务后，下一阶段才能开始构建特征，例如：

```text
ETF 收益率与动量
历史波动率
量价变化
正式折溢价及其滚动标准分
基金份额变化和估算净申购
ETF 相对基准强弱
跟踪差异和跟踪误差
指数趋势与估值状态
```

后续特征表中的每个字段必须继承 `available_at` 约束，训练集必须使用时间序列切分或滚动验证，禁止随机打乱后直接划分训练集和测试集。

---

## 20. 风险与限制

1. AKShare 封装的是第三方公开数据源，接口和字段可能变化。
2. 免费公开接口不提供生产级稳定性保证。
3. 历史前复权数据可能随未来除权事件变化。
4. NAV、份额与事件数据可能存在披露延迟。
5. 分钟数据历史范围有限，不适合作为长期高频训练的唯一来源。
6. ETF 份额历史回填请求量较大，必须限速、缓存和断点续传。
7. 数据缺失和异常不能简单删除，必须先定位来源与口径。

本项目用于量化学习与研究，不构成投资建议。回测结果不能代表未来收益。

---

## 21. 参考文档

- [AKShare 公募基金数据](https://akshare.akfamily.xyz/data/fund/fund_public.html)
- [AKShare 指数数据](https://akshare.akfamily.xyz/data/index/index.html)
- [AKShare 工具箱与交易日历](https://akshare.akfamily.xyz/data/tool/tool.html)
- [AKShare 数据说明](https://akshare.akfamily.xyz/data_tips.html)

