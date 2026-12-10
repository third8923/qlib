# A 股适配层（a_share）

本目录为 [qlib](https://github.com/microsoft/qlib) 增加 A 股可用能力，**不修改 qlib 核心代码**，全部以独立模块方式挂载。

## 解决什么问题

qlib 原生的 A 股支持"消费端成熟、生产端薄弱"：

| 能力 | 上游现状 | 本模块补齐 |
|---|---|---|
| 数据获取 | `get_data.py` 只从第三方 GitHub 下载 zip | 一键安装社区全量基线（约 1 分钟），或按接口增量更新 |
| 涨跌停 | 固定 `0.095` 一刀切 | 按板块区分（主板 10% / 创业板·科创板 20% / ST 5% / 北交所 30%） |
| T+1 | 仅靠标签位移隐式表达 | Exchange 层显式禁止当日买入当日卖出 |
| 费率 | 默认 0.15%/0.25%（已过时） | 现行佣金+印花税+过户费模型 |
| 中文文档 | 无 | 本文档 |

## 目录结构

代码按“基础设施层 → 业务模块 → 入口脚本 / Web 前端”组织，依赖方向单向向下。

```
a_share/
├── _core/                  # 共享基础设施层（私有包，不含业务逻辑）
│   ├── paths.py            # 全仓路径唯一来源（根目录、结果 CSV、生成配置、数据集）
│   ├── dates.py            # 交易日历读取 + 季度/窗口运算（含数值化季度比较）
│   ├── experiments.py      # mlflow file-store run 发现、指标解析、model_id 归属
│   ├── metrics.py          # 指标键表 METRIC_KEYS + risk_analysis + 格式化
│   ├── tabular.py          # CSV 台账读写（表头自愈、去重保留最新行）
│   ├── proc.py             # 子进程环境（PYTHONPATH / MLFLOW_ALLOW_FILE_STORE）与运行器
│   ├── yamlio.py           # ruamel round-trip（保留锚点/引号/注释）与 safe 加载
│   └── dataset.py          # qlib 初始化、行情读取、复权↔原始价换算、涨跌停带宽
├── data/                   # 数据获取与写入
│   ├── bootstrap_cn.py     # 社区全量 qlib 基线下载 + 校验 + 原子替换
│   ├── update_incremental.py # 按接口增量追加新交易日（qlib dump_update）
│   ├── fetch_daily.py      # baostock 日线抓取 + qlib 字段归一化 + 板块涨跌停字段
│   ├── calendar.py         # akshare/baostock 交易日历（含版本兼容）
│   └── build_dataset.py    # 调用 qlib dump_bin 生成二进制数据集
├── exchange/
│   └── cn_exchange.py      # CNExchange：显式 T+1 + 分板块涨跌停 + A股费率
├── models/                 # 模型库
│   ├── registry.py         # 模型/策略注册表（zoo、CLI、Workbench 共用）
│   ├── zoo.py              # 注册表 id → 独立 qlib 配置 → 训练 → 台账
│   └── mgt_dee.py          # MGT-DEE 自定义模型实现
├── config/
│   ├── workflow_lightgbm_cn.yaml  # 可直接运行的 A股 LightGBM/Alpha158 配置
│   ├── benchmark_latest.yaml      # 最新基线基准（社区数据）
│   └── generated/                 # tune.py 自动生成的对照实验配置
├── stock_profile.py        # 股票档案（名称/行业/板块）与列序规范化
├── model_signals.py        # 训练 run → 具名信号清单 + 索引台账
├── model_cli.py            # 模型训练 CLI（Workbench 任务调用）
├── train_all_models.py     # 全模型训练 + 每个模型出票
├── backfill_model_experiments.py # 为非 LightGBM 模型补齐 walk-forward 折
├── auto_retrain.py         # 条件驱动自动重训（季度/数据/绩效/手动 + 冷却期）
├── tune.py                 # 调训变体生成器 + 批量回测（同时提供 build_config）
├── walk_forward.py         # 滚动/季度折训练与汇总
├── run_benchmark.py        # 带 mlflow 3.x 兼容垫片的回测入口
├── report_benchmark.py     # 读取最近 run 的关键指标
├── predict_latest.py       # 从 pred.pkl 导出最新交易日选股清单
├── refresh_signals.py      # 按最新交易日重训并重建信号
├── repair_signal_prices.py # 为旧信号 CSV 回填原始价字段（幂等）
├── compat/
│   └── purepy_libs.py      # 无 MSVC 时的纯 Python 回退
└── examples/
    └── verify.py           # 端到端验证脚本
```

`_core` 的原则：路径、日期、mlflow、CSV、子进程这五类逻辑各自只实现一次，
入口脚本只负责编排。调整结果文件位置或日历解析方式时，只需改一处。

## 测试

自研代码有独立测试套件，全部离线运行（不训练模型、不下载数据），几秒完成：

```bash
pip install pytest
python -m pytest tests/a_share_layer -q
```

| 测试文件 | 覆盖内容 |
|---|---|
| `test_core_dates.py` | 季度解析/边界/跨年比较、日历读取与缺失数据集报错 |
| `test_core_tabular.py` | CSV 台账表头自愈、列序保持、去重保留最新行、BOM 处理 |
| `test_core_experiments.py` | mlflow run 发现、指标解析、`/api/runs` 字段契约 |
| `test_core_metrics.py` | 指标键表、格式化、risk_analysis 数值 |
| `test_core_yamlio.py` | YAML round-trip 保留锚点/别名/注释/引号 |
| `test_config_build.py` | 变体配置生成、滚动/季度折区间、backtest 窗口对齐 |
| `test_retrain.py` | 四种触发条件、冷却期否决、状态与历史持久化 |
| `test_signals.py` | 代码归一化、板块识别、复权↔原始价换算、列序 |
| `test_workbench_api.py` | 全部 Web API（读/写/错误码）、任务命令构造 |

## 启动与交付

### 启动工作台

双击仓库根目录的 **`启动工作台.bat`**，浏览器会自动打开 `http://127.0.0.1:8765`。

命令行等价：

```bash
python -m workbench.app                    # 默认 127.0.0.1:8765
python -m workbench.app --port 8888 --no-browser
```

前置条件：Python 3.13（qlib 原生扩展为 `cp313`）、已执行 `pip install -e .`、
数据集在 `~/.qlib/qlib_data/cn_data`。脚本会自动选 Python、检测端口占用、校验依赖。

完整排障说明见 [docs/启动与打包.md](../docs/启动与打包.md)。

### 生成交付包

双击仓库根目录的 **`打包交付.bat`**，或：

```bash
python -m a_share.package_delivery --list      # 预演清单，不写文件
python -m a_share.package_delivery             # 暂存 + 压缩，版本自动递增
python -m a_share.package_delivery --version 1.5.0
```

产物：

| 路径 | 说明 |
|---|---|
| `delivery/QuantDesk/` | 暂存目录，可直接试跑 |
| `delivery/QuantDesk-v<版本>.zip` | 交付包，顶层目录 `QuantDesk/` |
| `delivery/交付清单.json` | SHA-256、体积、构建时间、文件数 |

打包器会自动剔除 `__pycache__`/`*.pyc`、运行日志、可重新生成的滚动配置、
`workbench/tasks.jsonl`、本机训练历史，以及数百 MB 的数据包（单独分发），
并把 `.bat` 强制规范化为 UTF-8 + CRLF。

启动脚本与依赖清单的模板在 `packaging/`，随包分发，纳入版本管理。

## 快速开始

### 0. 安装依赖

```bash
cd D:/qlib
pip install -r a_share/requirements.txt
pip install -e .            # 安装 qlib 本体（含 Cython 扩展编译）
```

> **本机状态（已就绪 ✅）**：已安装 MSVC Build Tools（v14.44）到 `D:\VSBuildTools`，
> 并编译出原生扩展 `rolling.cp313-win_amd64.pyd` / `expanding.cp313-win_amd64.pyd`，
> qlib 已原生加载，**无需**纯 Python 回退。
>
> **如需在新机器复现原生编译**（VS 装在非默认盘时 distutils 不会自动发现，需手动注入环境）：
> ```powershell
> $py="...\python.exe"; $vc="D:\VSBuildTools\VC\Tools\MSVC\14.44.35207"; $sdk="C:\Program Files (x86)\Windows Kits\10"; $v="10.0.22621.0"
> $env:PATH="$vc\bin\Hostx86\x64;$sdk\bin\$v\x64;$env:PATH"
> $env:INCLUDE=@("$vc\include","$sdk\Include\$v\ucrt","$sdk\Include\$v\um","$sdk\Include\$v\shared","$sdk\Include\$v\winrt") -join ';'
> $env:LIB=@("$vc\lib\x64","$sdk\Lib\$v\ucrt\x64","$sdk\Lib\$v\um\x64") -join ';'
> $env:LIBPATH=$env:LIB; $env:DISTUTILS_USE_SDK="1"; $env:MSSdk="1"
> & $py setup.py build_ext --inplace
> ```
> 要点：MSVC bin 与 Windows SDK 的 `x64\rc.exe` 都要进 PATH（否则 `LNK1158`），
> `DISTUTILS_USE_SDK=1`+`MSSdk=1` 让 distutils 使用现有 SDK。
>
> **可选降级**：若某环境确实无编译器，`a_share/compat/purepy_libs.py` 仍提供纯 Python
> rolling 回退（入口导入 qlib 前调用 `install()`；`verify.py` 已内置）。另外，qlib 用多进程
> 并行加载特征，在受限环境可能报 `WinError 87`，初始化时加 `kernels=1` 即可。
> 完整依赖见根目录 `pyproject.toml`。

### 1. 全量基线：下载社区日更快照（推荐）

上游官方数据集已暂停，qlib 官方 README 现在推荐社区项目
[chenditc/investment_data](https://github.com/chenditc/investment_data)。该项目每天发布一个
`qlib_bin.tar.gz`（当前约 546 MB），覆盖全部 A 股，解压即是可被 qlib 直接读取的二进制数据集。
相比逐只股票调用接口（约 5000 次请求），这是最快的全量基线方案。

```bash
# 只查询最新发布版本，不下载
python -m a_share.data.bootstrap_cn check \
    --target_dir ~/.qlib/qlib_data/cn_data

# 安装/更新到最新版本（先下载到临时目录，校验 SHA-256，再原子替换）
python -m a_share.data.bootstrap_cn install \
    --target_dir ~/.qlib/qlib_data/cn_data
```

输出示例（`check`）：

```json
{
  "latest_tag": "2026-11-24",
  "latest_trade_date": "2026-11-24",
  "installed_tag": null,
  "needs_update": true
}
```

要点：

- 安装是事务性的：校验失败不会改动现有数据；成功时旧目录会被改名为
  `cn_data.bak-YYYYMMDD-HHMMSS` 同级备份，可随时回退。
- 数据目录内会写入 `_a_share_baseline.json`，记录 release tag、目标交易日、SHA-256，
  下次 `check` 据此判断是否需要更新。
- 国内网络较慢时可走镜像前缀，例如 `--mirror https://gh-proxy.com`。默认启用 8 路 Range 分段并发下载；若中途失败，可用 `--resume <qlib-baseline-*目录>` 复用已下载分段继续。分段下载会校验 HTTP 206，避免镜像偶发忽略 Range 导致文件损坏；最终仍以整包 SHA-256 为准。
- 该基线包含标准字段（`open/high/low/close/volume/amount/factor/change`），
  **不包含**本项目自造的 `limit_up_pct` / `limit_dn_pct` / `preclose`。用该基线跑回测时，
  在 workflow 中把 `use_board_limits` 设为 `false`；若需要分板块涨跌停，请用后面的自建方案。

### 2. 增量更新：只追加新交易日

基线装好后，日常更新不必再下载整包。脚本从已安装二进制文件读取每只股票最后若干条有效锚点
（`close/factor/volume/amount/adjclose/vwap`），按同一归一化基准重算新行，再调用 qlib 原生
`DumpDataUpdate` 追加，不重建全量数据。`volume` 和 `amount` 必须与基线对齐（基线为
“手数×首日收盘价”和“千元”），否则 Alpha158 等量价特征会出现数量级错误。

默认抓取源是 **snapshot 批量快照**（`fetch_daily_snapshot.py`）：只差 1 个交易日时，腾讯批量行情
接口约 50 只/请求、全市场约 30 秒完成。`close/factor/amount/adjclose` 与逐股 K 线零误差，
`open/high/low/volume` 误差 <0.4%（科创板成交量已按股/手差异修正）。若缺口 >1 天、遇除权、
停牌或新股，自动对受影响个股回退逐股 K 线。逐股源 `akshare` 已去掉每只股票无用的“查上市首日”
请求（3→2 次/股）并关闭进度条刷屏，仍保留作为兜底；`baostock` 串行（2–3 小时）仅兼容保留。

```bash
# 日更（推荐）：批量快照，秒级；自动同步成分日期并写 data_state.json
python -m a_share.data.update_incremental \
    --qlib_dir ~/.qlib/qlib_data/cn_data \
    --raw_dir ~/.qlib/a_share_incremental \
    --source snapshot --end 2026-12-01

# 强制逐股（兜底）/ 旧串行源
python -m a_share.data.update_incremental --source akshare --end 2026-12-01
python -m a_share.data.update_incremental --source baostock --end 2026-12-01

# 纳入新上市股票（默认用本地成分表，不额外发现）
python -m a_share.data.update_incremental --source snapshot --live_symbols --end 2026-12-01

# 周/月校准：下载最新全量基线到临时目录并逐字段比对，默认不替换
python -m a_share.data.calibrate_full --mirror https://gh-proxy.com --sample 200

# DumpDataUpdate 只刷新 all.txt；同步 csi300 等静态成分股的日期（增量脚本已自动调用）
python -m a_share.data.sync_instruments --qlib_dir ~/.qlib/qlib_data/cn_data
```

- `--universe` 支持 `all/csi300/csi500/sse50`，也可用 `--symbols SH600519,SZ000001` 指定。
- 仅写 CSV、不改 qlib 数据时加 `--no_apply`，可用于先核对结果。
- 追加前可用 `--backup_dir <dir>` 再做一份完整备份（复制约 500 MB，默认不做）。
- 价格从锚点按原始收盘涨跌幅递推，避免腾讯 hfq 价格按分取整导致的 factor 漂移；`adjclose`
  按基线恒定的 `adjclose/close` 比例生成，`vwap = 10 * amount / volume`。
- 快照安全门：快照时间戳必须等于目标交易日，且“快照昨收”与锚点原始收盘偏差需 <0.15%，
  否则视为除权/停牌/缺口并回退逐股，绝不会用错复权因子。
- 运行目录会写 `_progress.json`（done/total/pct/eta），工作台任务中心据此显示实时百分比。
- `data_state.json` 记录增量后的真实数据日期；`_a_share_baseline.json` 仍是全量包出处，不被覆盖。

## 增量更新：为什么以前又慢又卡

### 三个根因（已修复）

**① `--end` 默认取"今天"，周末/节假日必然空转**

原实现把"今天"当作目标交易日。周日运行时快照时间戳对不上，**每一只股票**都被判为过期
并回退到逐股 K 线抓取。现在 `--end` 默认解析为"真实交易日"：

```bash
# 不用传 --end 也行，会自动对齐到最新交易日
python -m a_share.data.update_incremental

# 显式传周末也会被纠正，并打印原因
python -m a_share.data.update_incremental --end 2026-12-06
#   note: 2026-12-06 是周日（非交易日），已对齐到 2026-12-04
```

**开盘前传"今天"会被压到行情实际日期**：行情快照的时间戳是"市场走到哪一天"的硬证据。
12-10 开盘前快照仍显示 12-09，此时即使显式传 `--end 2026-12-10`，也会以 12-09 为目标，
而不是退回本地日历末尾（旧版在日历停于 12-04 时会错误地对齐到 12-04，漏掉 12-05~12-09）：

```bash
python -m a_share.data.update_incremental --end 2026-12-10
#   note: 2026-12-10 尚无行情（市场停在 2026-12-09）；交易日历停在 2026-12-04，
#         行情已到 2026-12-09；目标设为 2026-12-09
```

工作台「增量更新到最新交易日」不再注入当天日期，完全由程序按上述规则判定。

**本地交易日历自动扩展**：qlib 的 bin 按日历下标寻址，中间插入日期会让所有品种错位，
所以只在**末尾追加**。每次更新前用权威在线日历（akshare，失败降级 baostock）把
`calendars/day.txt` 扩展到目标日，追加前自动备份为 `day.txt.bak-YYYYMMDD-HHMMSS`；
这样 `data_state.json` 的 `last_trade_date` 与真实行情日保持一致。
在线日历不可用时更新照常进行，日历保持不变并打印非致命提示。

**② Windows 临时端口耗尽（这是"卡住"的真凶）**

系统动态端口只有 **1000 个**（`netsh int ipv4 show dynamicport tcp` → 30000–30999），
而 akshare 每次 HTTP 请求都新建连接，关闭后端口滞留 TIME_WAIT **2 分钟**。
全市场 5565 只 × 2 次请求 ≈ 1.1 万连接，远超 1000 端口预算 → 连接失败
`WinError 10048: Only one usage of each socket address` → 阻塞重试 → 表现为"卡住 + 大量失败"。

修复：所有请求走同一个带连接池的 `requests.Session`（`fetch_daily_akshare.install_connection_reuse`），
实测 TIME_WAIT 从 849 降到可控水平，单标的耗时从 199ms 降到 29ms。

**③ akshare 每次都下载两年、640 根 K 线**

`ak.stock_zh_a_hist_tx` 按"每 2 个自然年"循环请求，每次返回 640 根 K 线（约 61 KB JSON），
而我们只需要锚点之后的几根。实测：原始 HTTP 请求 80ms，akshare 包装后 570ms——**85% 是白费**。

修复：`a_share/data/fetch_daily_fast.py` 只请求所需窗口 + 40 根 K 线（约 5.7 KB），
实测 29ms/只，且经 `rescale_to_anchor` 后与 akshare **数值完全一致**（相对误差 4.76e-16）。

### 实测对比

| 指标 | 修复前 | 修复后 |
|---|---|---|
| 300 只耗时 | 279 s | **49 s** |
| 单只耗时 | 930 ms | **29 ms** |
| 失败数 | 248（40%） | **0** |
| 全市场预估 | ~86 min | **~5 min** |
| TIME_WAIT 峰值 | 849 | 稳定低位 |

### 新增开关

```bash
# 断点续传：只补上次未成功的标的（中断后接着跑）
python -m a_share.data.update_incremental --resume

# 忽略上次记录，强制全量
python -m a_share.data.update_incremental --fresh

# 并发数：腾讯源超过 12 会拒绝连接，默认 8 是甜点
python -m a_share.data.update_incremental --workers 8

# 如需北交所（腾讯源无数据，默认剔除 607 只）
python -m a_share.data.update_incremental --include_bse
```

### 状态分类

报告里的计数现在如实反映数据状况，不再把"无数据可加"算作失败：

| 状态 | 含义 |
|---|---|
| `ok` | 成功写入新交易日 |
| `no_new_bar` | 锚点之后源无新数据（退市/长期停牌） |
| `stale_anchor` | 锚点与源窗口无重叠（已退市） |
| `failed` | 网络或解析错误（可 `--resume` 重试） |

`delisted_or_suspended` 字段汇总前两者，健康运行的 `failed` 应为 0。

### 排障

```bash
# 先小样本验证，别直接赌全市场
python -m a_share.data.update_incremental --limit 20 --no_apply

# 查看端口是否耗尽（数字接近 1000 说明有问题）
netstat -ano -p TCP | findstr TIME_WAIT | measure

# 查看某次运行的台账与报告
cat ~/.qlib/a_share_incremental/run-*/ledger.jsonl
cat ~/.qlib/a_share_incremental/run-*/_incremental_report.json
```

> 长期建议：逐股抓取始终受源站限流约束。若要做周度全量校准，用
> `python -m a_share.data.bootstrap_cn install` 直接拉社区全量包（546 MB，解压即用）更稳。

## 最新信号日的全部信号

工作台「信号看板」默认打开「当日全部」：按信号日聚合全部模型榜单并集（7 模型 × Top30 → 75 只），保留各模型名次/得分、票数、最佳名次与均分，支持日期切换、模型/票数/关键词筛选、排序、批量导出与公众号文章。接口 `/api/signals/day?date=YYYY-MM-DD`，导出伪文件 `__day__@<date>`。

出票依赖 run 的 `pred.pkl`，数据更新后旧 run 的预测日期不变，所以信号日会落后于数据日。要得到最新信号日的全部信号，需重训到新日期：

```bash
python -m a_share.refresh_signals --dry-run                  # 预览 7 个模型的新配置
python -m a_share.refresh_signals --end 2026-12-01 --topk 30 # 全部重训并出票
python -m a_share.refresh_signals --models lgbm_alpha158     # 只重训指定模型
```

脚本逐模型调用 `zoo.train_model(test_end=<日期>)`，再从新 run 生成 `<model>_<date>.csv` 并写入 `model_signal_index.csv`；旧信号保留，可切换日期回看。单模型也可手动：`python -m a_share.model_cli --model <id> --test-end <日期>` 后在模型实验室出票。

Python 接口同样可用：

```python
from a_share.data.bootstrap_cn import check, install
from a_share.data.update_incremental import fetch_incremental, apply_update

print(check("~/.qlib/qlib_data/cn_data"))
install("~/.qlib/qlib_data/cn_data")

report = fetch_incremental(symbols, "~/.qlib/qlib_data/cn_data", "~/.qlib/a_share_incremental", "2026-11-25")
apply_update("~/.qlib/a_share_incremental", "~/.qlib/qlib_data/cn_data")
```

### 3. 自建全量数据（仅在需要自定义字段时使用）

```bash
# 小样本冒烟测试（5只股票，约1分钟）
python -m a_share.data.fetch_daily \
    --symbols sh.600519,sz.000001,sz.300750 \
    --start 2020-01-01 --end 2023-12-31 \
    --out ~/.qlib/a_share_raw

# 全沪深300
python -m a_share.data.fetch_daily \
    --universe csi300 --start 2008-01-01 --end 2023-12-31 \
    --out ~/.qlib/a_share_raw

# 全市场 A 股（约5000只，耗时较长，建议夜间跑）
python -m a_share.data.fetch_daily \
    --universe all --start 2005-01-01 --end 2023-12-31 \
    --out ~/.qlib/a_share_raw
```

> **注意**：baostock 使用单 IP 单会话机制，不支持多进程并发登录，脚本已默认串行抓取并在会话掉线时自动重连重试。

### 4. 转换为 qlib 二进制数据集

```bash
python -m a_share.data.build_dataset \
    --raw_dir ~/.qlib/a_share_raw \
    --qlib_dir ~/.qlib/qlib_data/cn_data \
    --csi_list csi300
```

产出：
```
~/.qlib/qlib_data/cn_data/
├── calendars/day.txt
├── instruments/all.txt
├── instruments/csi300.txt
└── features/sh600519/{open,high,low,close,volume,amount,factor,change,preclose,limit_up_pct,limit_dn_pct}.day.bin
```

### 5. 验证数据

```bash
python -m a_share.examples.verify --check_data
```

### 6. 运行回测

> 使用社区基线数据时，`benchmark_latest.yaml` 已把 `use_board_limits` 设为 `false`，
> 因为基线没有 `limit_up_pct/limit_dn_pct` 字段。使用第 3 节自建数据时才需要保留 `true`。

```bash
# 最新数据基准（社区基线 + CNExchange，显式 T+1 + A股费率）
python -m a_share.run_benchmark a_share/config/benchmark_latest.yaml

# 读取最近一次 run 的关键指标
python -m a_share.report_benchmark --mlruns D:/qlib/mlruns
```

`run_benchmark.py` 内含 mlflow 3.x 兼容垫片（qlib 依赖 `mlflow<3.13`，且 mlflow 3.x
将 `MlflowClient`/`start_run` 移出了旧命名空间），无需修改 qlib 核心源码。
回测记录还会用到 qlib 的可选依赖 `gym`（`pip install gym`）。

## 信号更新慢：根因与修复

数据更新后信号仍停在旧日期，是因为 `pred.pkl` 只覆盖训练时的测试区间末日。
要让信号前进到最新交易日，必须**重新训练**（预测本身不能外推）。实测分析如下。

### 单模型耗时构成（csi300，2022→2026）

| 阶段 | 耗时 | 说明 |
|---|---|---|
| Loading data（Alpha158 求值 158 个因子） | 185 s | 单线程、CPU 密集，占 99% |
| CSRankNorm（截面排名归一化） | 118 s + 88 s | 每个因子一次 `groupby(datetime).rank()` |
| LGBM 实际训练 | 数十秒~数分钟 | 依模型而定 |

**关键事实**：这些开销与模型无关，4 个 DatasetH 模型（lgbm/xgb/catboost/linear）
的处理器配置**完全相同**，却各自重算了一遍。

### 修复一：并行训练（已实测）

`refresh_signals` 新增 `--jobs`，默认 3。每个模型的训练本来就是独立子进程：

| 场景 | 串行 | 并行 (jobs=3) |
|---|---|---|
| 2 个模型 | 20.1 min | **11.2 min**（1.8×） |
| 7 个模型（推算） | ~70 min | **~25 min** |

```bash
python -m a_share.refresh_signals --end 2026-12-04 --jobs 3
```

### 修复二：时序数据集模型的内存上限

`TSDatasetH` 模型（GRU / Transformer / MGT-DEE）会为每个「股票×交易日」
生成一个 `step_len=20` 的滑动窗口。按 800 只股票 × 1192 天计算：

```
800 × 1192 × 20 × 158 × 4 bytes ≈ 11.3 GB / 模型
```

3 个并发就是 34 GB，且窗口构建是纯 Python 循环，会互相拖死。
实测 3 个并发跑 22 分钟**零输出、各占 5 GB**。因此：

- 全部为时序模型时，自动把并发压到 1，并打印原因；
- 混合批次（如 lgbm + gru）保持请求的并发，因为便宜的模型能填满空槽。

### 修复三：epoch 预算不一致（4 小时 → 36 分钟）

注册表默认 `n_epochs=80, early_stop=10`。`mgt_dee` 实测 **每 epoch 约 3 分钟**：

- 80 epoch = **约 4 小时**，信号刷新永远跑不完；
- `train_all_models.py` 早就用 `NEURAL_OVERRIDES` 把预算压到 12，但
  `refresh_signals` 走的是另一条路径，没有应用它。

现在两条路径共用同一套预算（`NEURAL_REFRESH_OVERRIDES`）：

| 模型 | n_epochs | early_stop | batch_size |
|---|---|---|---|
| gru / transformer | 12 | 4 | 4096 |
| mgt_dee | 12 | 4 | 4096（hidden=48） |

`--dry-run` 也会应用，可直接核对生成的配置：

```bash
python -m a_share.refresh_signals --models mgt_dee --dry-run
# 生成的 yaml 中 n_epochs 应为 12，而不是注册表默认的 80
```

### 关于「模型复用」

训练好的模型确实保存在 run 的 `params.pkl` 里（`LGBModel` 等对象），可以加载。
但**特征仍需按完整历史重建**：实测只预测 3 个新交易日，特征构建仍要 194 秒，
与训练同一量级的 99%。所以「加载模型只预测几天」只能省掉训练的那几分钟，
无法解决根本问题。

> 结论：信号更新的成本由 qlib 的特征构建决定，`kernels>1` 实测更慢
> （4 核 0.20×、8 核 0.14×，进程启停开销远大于收益）。并行模型是当前
> 唯一有效的加速手段。

## 任务中心日志乱码

### 根因

子进程 `sys.stdout.encoding` 在中文 Windows 上是 **GBK**，而父进程按 **UTF-8**
解码管道。中文和 tqdm 的进度条字符（`█` U+2588、`━` U+2501）因此损坏：

实测同一段脚本：

| 子进程编码 | 替换字符(U+FFFD) | 中文完整 |
|---|---|---|
| GBK（修复前） | 31 | ✗ |
| UTF-8（修复后） | **0** | ✓ |

### 修复

`a_share/_core/proc.workflow_env()` 现在强制设置 `PYTHONIOENCODING=utf-8`。
所有子进程（训练、回测、数据更新、workflow 任务）都经过这个函数，因此
一处修复全覆盖。

```python
# a_share/_core/proc.py
env[PYTHONIOENCODING_ENV] = UTF8_ENCODING   # 始终覆盖继承值
```

历史遗留的损坏记录也已清理（`tasks.jsonl` 中 20 个 U+FFFD 归零，JSON 全部有效）。

### 验证

```bash
python -m pytest tests/a_share_layer/test_task_encoding.py -q
```

覆盖：环境变量是否被强制、中文能否往返、tqdm 进度条字形能否存活、
以及 GBK 下确实会损坏（证明修复是必要的）。

## 仪表盘性能

`/api/data/status` 曾用 `rglob()` 遍历约 7.4 万个特征文件来统计数据集体积，
**首次调用 11.5 秒**，导致总览页长时间空白。现在改为：

- 对特征目录按固定步长**随机抽样**估算（之前取前 400 个目录会低估 5 倍，
  因为目录按交易所前缀排序、大小差异极大）；
- 结果写入 `<provider>/.a_share_size_cache.json`，TTL 1 小时。

| 场景 | 修复前 | 修复后 |
|---|---|---|
| 冷启动 | 11,469 ms | **1,642 ms** |
| 磁盘缓存命中 | — | **474 ms** |
| 估算精度 | — | 与实际 0.68 GB 一致 |

## 另外两个已修复的显示缺陷

**首页 KPI 空白**：`overview()` 直接把「最新目录」当作最新运行，
但训练中断会留下**没有指标的空壳 run**，导致 KPI 面板全空。
现在只选择有指标或 `pred.pkl` 的已完成运行（新增 `completed_run_count` 字段）。

**虚假的 "watchlist" 模型**：共识看板会把 `watchlist_2026-11-27.csv`
按文件名前缀当成模型 `watchlist`，导致模型数虚高、与「当日全部」视图不一致
（5 vs 4 个模型）。现在只有**注册表里真实存在的模型 id** 才会被前缀识别。

## 从“能跑”到“可用”：调训阶梯

当前基准（2022-01-01 → 2026-11-27，CSI300，Topk50/Drop5）含成本超额年化
5.425%、IR 0.4727，但 IC 仅 0.0118，LightGBM 第 6 轮即早停，说明信号还没到
可独立实盘的水平。建议按下面三层推进，每层都设硬门槛。

### 第 1 层：数据/交易规则正确

1. 每日收盘后用 `bootstrap_cn install` 更新基线，确认日历最后一天是最新交易日。
2. 回测里保留 `CNExchange` 的显式 T+1 与 A 股费率；社区基线缺涨跌停字段时，
   先用 `$change >= 0.098` / `$change <= -0.098` 做保守过滤，不再让涨跌停价成交。
3. 出票前用 `predict_latest.py` 过滤停牌、涨跌停边界；真实下单还要人工确认 ST、
   上市天数、停复牌公告。

**验收线**：数据日期不过夜；至少 3 只样本股手工核对 qlib 读数与行情软件一致；
回测无未来函数（标签为 `Ref($close,-2)/Ref($close,-1)-1`，与 T+1 收盘成交匹配）。

### 第 2 层：研究调训（可复现对照）

```bash
# 查看全部候选变体
python -m a_share.tune --list

# 只生成配置，不跑
python -m a_share.tune --variants feat_rank_lgbm,label5d_rank_lgbm,csi500_rank_lgbm --dry-run

# 实跑：先记录当前 run 为 baseline，再跑一个变体
python -m a_share.tune --include-baseline --variants feat_rank_lgbm --run

# 汇总结果在 a_share/tuning_results.csv，日志在 a_share/tuning_logs/
```

三个变体分别测试：**截面特征标准化**（消除价格等级/波动率 regime 漂移）、
**5 日标签**（降低单日噪声，需配合每周调仓评估）、**CSI500 池**（扩大选股空间）。
下一步可继续加：行业/市值中性化（需自建带字段数据）、多折 walk-forward、
LightGBM → Transformer、组合层行业/个股权重上限。

**验收线**（至少 3 个独立年度段或 3 折 walk-forward 同时满足）：

| 指标 | 门槛 |
|---|---|
| IC 均值 / RankIC 均值 | ≥ 0.03 |
| ICIR / RankICIR | ≥ 0.30 |
| 含成本超额年化 | ≥ 8% |
| 含成本信息比率 IR | ≥ 0.80 |
| 超额最大回撤 | ≥ -20% |
| 早停轮次 | > 30（否则输出模型未充分训练） |

未达标时不要上实盘；优先换标签/调仓周期和特征预处理，而不是继续堆树深。

实测（2026-11-29，同一 CSI300/2022→2026 区间）：

| 变体 | IC | RankIC | 含成本超额年化 | IR | 超额回撤 | 早停轮次 |
|---|---|---|---|---|---|---|
| baseline | 0.0118 | 0.0097 | 5.43% | 0.473 | -17.61% | 6 |
| feat_rank_lgbm | 0.0111 | 0.0046 | 7.48% | 0.565 | -21.97% | 91 |
| label5d_rank_lgbm | 0.0294 | 0.0471 | 6.03% | 0.659 | -21.51% | 38 |

结论：截面标准化 + 正则化解决了早停过快，5 日标签明显提升了 IC/RankIC，
但 IR、回撤仍未过线。候选的下一步是 `label5d_weekly`（标签与调仓周期对齐）
和 `limit_guard_lgbm`（回测阶段也禁止涨跌停价成交），两个配置已生成但尚未实跑。
`label5d_rank_lgbm` 首次运行因 pandas 2.3 + `CSZScoreNorm` 的 groupby.apply 崩溃，
已改为标签截面 rank 归一化后重跑成功。

### 模型选型与滚动训练

**当前模型：LightGBM（`LGBModel`）+ Alpha158。** 环境已装 `lightgbm 4.7.0` 和
`scikit-learn 1.9.1`；XGBoost / CatBoost / PyTorch 未安装，qlib 会自动跳过对应模型。

- 继续用 LightGBM：表格量价特征上的强基线，单折约 8 分钟可复现。
- 当前瓶颈不是模型容量，而是标签噪声和验证集错配（正则化后早停从 6 轮→91 轮，
  5 日标签把 IC 从 0.0118→0.0294），先把这些调到位再谈换模型。
- 建议加一个 `LinearModel`（sklearn）对照：若线性模型 IC 接近 LightGBM，
  说明特征本身弱，换 XGBoost/Transformer 也救不了。
- 只有在滚动验证稳定过线后，才值得装 PyTorch 试 TRA/IGMTF 等深度模型。

**必须滚动训练。** 固定切分（train 2010-2019 / valid 2020-2021 / test 2022-2026）
等于拿 2019 年的模型预测 2026 年，早停点也是 2020-2021 定的，无法适应风格切换。
`walk_forward.py` 每年独立生成一折：滚动 8 年训练 + 紧邻 1 年验证 + 1 年测试，
`fit_end_time` 严格卡在训练段末尾防止归一化泄漏。

```bash
# 先看 5 折窗口（不跑）
python -m a_share.walk_forward --dry-run

# 实跑 5 折，汇总到 a_share/walkforward_results.csv
python -m a_share.walk_forward \
    --base a_share/config/generated/label5d_rank_lgbm.yaml \
    --test-years 2022 2023 2024 2025 2026 --run

# 改用 expanding 窗口（2010 起全部历史）
python -m a_share.walk_forward --mode expanding --run
```

**滚动验收线**：5 折中至少 3 折 IC ≥ 0.03、含成本 IR ≥ 0.8；
且指标标准差不能过大（IC std ≤ 0.02），否则说明策略只在特定年份有效。

### 实盘节奏：每季度重训

实盘按季度更新模型：每季度初用**截至上上个季度末**的数据训练（避免用到尚未结束的季度），
紧邻的上个季度做验证，当前季度做样本外跟踪。例如 2026Q4 的模型：训练到 2026-06-30、
验证 2026-07-01→09-30、测试 2026-10-01→11-27。`fit_end_time` 卡在训练段末尾，
不会把验证/测试数据泄漏进归一化。

```bash
# 生成并检查当前季度的训练窗口（不跑）
python -m a_share.walk_forward --test-quarter 2026Q4 --dry-run

# 实盘季度重训 + 回测
python -m a_share.walk_forward --test-quarter 2026Q4 --run

# 训练完后立即出当季最新持仓
python -m a_share.predict_latest --run_id <rid> --topk 50
```

每季度重复即可（把 `--test-quarter` 改成新季度）。若滚动 IC 连续两季度下滑，
可提前触发重训或降低仓位。

### 自动触发重训（条件驱动）

手动每季度跑一次容易漏，用 `auto_retrain` 把四种触发条件做成状态机，交给
Windows 任务计划程序或任意调度器每天调用一次即可。四个条件满足**任意一个**
就触发（冷却期可否决非强制触发）：

| 触发 | 配置项 | 含义 |
|---|---|---|
| 季度 | `quarterly: true` | 数据所在季度与上次训练季度不同 → 换季重训 |
| 数据 | `min_new_days: 20` | 相对上次训练的数据截止日新增 ≥ N 个交易日 |
| 绩效 | `degrade_window: 2` / `ic_floor: 0.02` | 最近 N 折 IC 单调下降，或最新 IC 低于下限 |
| 手动 | `--force` | 无条件重训，跳过冷却期 |

策略全部写在 `a_share/config/retrain_policy.yaml`（阈值、base 配置、是否出票、
topk 都可改）。状态记录在 `a_share/retrain_state.json`，每次判定与执行追加到
`a_share/retrain_history.jsonl`，可审计。

```bash
# 1. 只判定，不训练（适合每天定时探测）
python -m a_share.auto_retrain --check

# 2. 判定并在到期时训练 + 自动出票
python -m a_share.auto_retrain --run --notify

# 3. 强制重训当前季度（忽略冷却期）
python -m a_share.auto_retrain --force --run --notify
```

`--notify` 会生成 `a_share/retrain_status.md` 状态报告（检查时间、数据日期、
触发原因、本轮指标），供调度系统或微信推送读取。配合 Windows 任务计划程序：
每天 09:00 执行 `python -m a_share.auto_retrain --run --notify`，系统会自动判断
是否到期；到期则训练，否则跳过，无需人工干预。

**已修复的两个隐患**：`walk_forward.data_end()` 现在从日历动态读最后交易日，
不再硬编码；跨年季度比较改用 `(年, 季度)` 数值比较，且请求超出数据范围的
季度会直接报错而不是生成无效区间。

### 第 3 层：出票与模拟盘

```bash
# 从最近一次 run 导出最新交易日选股清单
python -m a_share.predict_latest --topk 50

# 指定 run、自定义输出
python -m a_share.predict_latest \
    --run_id <rid> --topk 30 --output D:/qlib/watchlist.csv
```

输出包含 `rank/date/instrument/score/$close/$volume/$change`，默认写到
`a_share/signals/watchlist_<date>.csv`。先跑 1—3 个月模拟盘，逐日记录实际成交价、
滑点与未成交原因，再与回测对比。

**验收线**：模拟盘超额与回测偏离 < 3 个百分点/年；单日滑点中位数 < 10bp；
无因涨跌停/停牌导致的无效委托；训练→出票全流程可在 30 分钟内复现。

## 字段说明

生成的 CSV 每行一只股票一天，字段：

| 字段 | 含义 |
|---|---|
| `open/high/low/close` | 后复权价，按首日收盘归一化为首日=1 |
| `volume` | 成交量（已按 factor 调整） |
| `factor` | 后复权因子/首日价，qlib 用它做 100 股整手取整 |
| `change` | 真实日涨跌幅=baostock `pctChg/100`，用于涨跌停判定 |
| `preclose` | 未复权前收盘价 |
| `limit_up_pct` / `limit_dn_pct` | 该股当日涨跌停幅度（正数），供 CNExchange 表达式使用 |

## 自定义交易规则

在 workflow 的 `exchange_kwargs.exchange.kwargs` 中调整：

```yaml
exchange:
    class: CNExchange
    module_path: a_share.exchange.cn_exchange
    kwargs:
        open_cost: 0.00026      # 买入：佣金(万2.5) + 过户费(0.001%)
        close_cost: 0.00076     # 卖出：佣金 + 印花税(0.05%) + 过户费
        min_cost: 5
        enforce_t1: true        # 显式 T+1
        use_board_limits: true  # 启用分板块涨跌停
        limit_buffer: 0.001     # 涨跌停判定缓冲，避免浮点边界
```

如需关闭某项规则，设为 `false` 即可回退到 qlib 默认行为。

## 数据源说明与已知限制

- **chenditc/investment_data**（基线源）：qlib 官方 README 推荐的社区日更数据集，`qlib_bin.tar.gz` 解压即用，适合全量基线和快速回滚；缺自定义涨跌停字段。
- **baostock**（增量源）：免费、无需 token、国内访问稳定；提供前/后复权与真实涨跌幅。缺点是不支持多会话并发，全市场抓取较慢。
- **akshare**（辅助）：用于交易日历与接口兜底。注意 akshare ≥1.20.45 将 `tool_trade_date_hist_sina` 改名为 `calendar_trade_date_hist_sina`，本模块已做兼容；部分 akshare 接口依赖外网（如北交所 `bse.cn`），在受限网络下可能失败，不影响主流程。
- **涨跌停**：主板 ST 5%、主板 10%、创业板/科创板 20%、北交所 30%；新股上市首日按"无限制"处理（0.99）。未处理盘中临时停牌、退市整理期等特殊情形。
- **T+1**：在 Exchange 的 `check_order` 层禁止当日买入的股票当日卖出。资金 T+1 结算由 qlib Position 的 `cash_delay` 机制处理。

## 与上游同步

本 fork 跟踪 `https://github.com/microsoft/qlib`。同步上游后，`a_share/` 目录不受影响：

```bash
git remote add upstream https://github.com/microsoft/qlib.git
git fetch upstream
git merge upstream/main     # 或 rebase
```

若上游改动了 `Exchange` 构造函数签名，需相应调整 `cn_exchange.py`。
