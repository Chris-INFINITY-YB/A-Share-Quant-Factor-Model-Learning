# A 股单标的 ETF 数据流水线

本仓库实现 `ETF_DATA_ACQUISITION_TASK.md` 的日频数据底座：ETF 未复权/后复权行情、正式 NAV、基金份额、分红与拆分折算事件、中证基准指数、不可覆盖的 Raw 快照、增量 Curated 数据及机器可读质量报告。它只负责数据获取与时点对齐，不包含因子、模型或回测。

## 安装与配置

建议使用 Python 3.11 或 3.12 创建独立虚拟环境：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip freeze > requirements-lock.txt
```

编辑 `config/assets.yaml`，尤其确认交易所、上市日和基准指数。CLI 的 `--symbol` 会覆盖配置中的目标代码，但交易所仍取配置值。默认样例是上交所 `588000` 与科创 50 `000688`；基金名称含“科创”不代表一定跟踪该指数。

## 使用

```powershell
python scripts/backfill.py --symbol 588000 --start 20200928 --end 20251231
python scripts/update_daily.py --symbol 588000
```

可用 `update_daily.py --end YYYYMMDD` 固定增量运行的结束日期。若本地已更新到结束日，脚本不会发出网络请求。

## 数据口径与文件

- `data/raw/`：每次请求独立 Parquet 快照及同名 JSON 元数据，含接口、参数、AKShare 版本、UTC 抓取时间、行数和 SHA-256。临时文件原子落盘，空响应不会伪装成成功。
- `data/curated/etf_daily.parquet`：`raw/hfq` 两套行情，换手率统一为小数。
- `data/curated/etf_nav.parquet`：正式 NAV；保守设定 T 日 NAV 的 `available_at` 为 T+1 00:00（上海时间）。
- `data/curated/etf_shares.parquet`：统一为 `share`。上交所源值按万份乘 10,000；每日全市场响应按日期缓存。
- `data/curated/benchmark_daily.parquet`：成交量由万手换成股，成交额由亿元换成元。
- `data/curated/corporate_actions.parquet`：统一分红、拆分和折算结构。
- `data/curated/daily_dataset.parquet`：以基准交易日为主索引，保留 NAV/份额观察日和陈旧天数。折溢价严格使用 `raw_close / nav - 1`。
- `data/reports/data_quality.json`：行数、重复、日期错配、OHLC、缺失、陈旧程度、极端值及失败请求。
- `data/reports/failed_requests.json`：失败清单；后续运行利用日期缓存断点续传。
- `data/reports/diffs/`：上游历史值变化时生成差异 CSV，已存历史不会被静默覆盖。

异常只标记和报告，不自动删除。后续构造 T 日信号时仍须检查 `available_at <= decision_time`。

深交所注意：AKShare 当前份额接口只提供最近交易日快照，不能伪装为完整历史。流水线保存最新快照，并在失败清单和质量报告中显式反映覆盖范围。

## 测试

测试完全离线：

```powershell
python -m pytest -q
```

覆盖字段映射、六位代码、百分比/单位、排序去重、OHLC、空响应、Raw 写入、折溢价、观察日/年龄、差异报告、幂等和断点缓存。

本项目仅用于量化学习与研究，不构成投资建议。
