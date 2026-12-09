# QuantDesk 模型架构设计（v2 模型实验室）

## 1. 目标与边界

1. **保留现有系统**：原 `benchmark_latest.yaml`、`tune.py`、`walk_forward.py`、`auto_retrain.py`、`predict_latest.py` 与工作台全部继续可用；新架构是增量层，不替换旧入口。
2. **统一口径**：所有模型共用同一份 A 股数据、同一回测区间、同一交易成本/T+1 规则、同一评价指标（IC / RankIC / 含成本超额 / IR / 最大回撤）。
3. **可复用**：模型、策略、数据集、评价、产物全部通过注册表 + 配置驱动；新增模型只改注册表，不碰 UI 和 runner。
4. **前沿但克制**：以“样本外是否仍有经济价值”为验收口径，不把论文相对提升当成实盘收益承诺。

## 2. 分层架构

```
┌──────────────────────────────────────────────────────────────┐
│  UI 层  workbench/static/app.js                               │
│  总览 / 回测 / 调训 / 滚动 / 信号 / 数据 / 任务 / 重训 / 模型实验室 │
└───────────────┬──────────────────────────────────────────────┘
                │ HTTP JSON
┌───────────────▼──────────────────────────────────────────────┐
│  服务层  workbench/api/{data,runner,exports,models}.py        │
│  只读分析 / 异步任务 / 文件导出 / 模型注册与GPU信息             │
└───────────────┬──────────────────────────────────────────────┘
                │ subprocess
┌───────────────▼──────────────────────────────────────────────┐
│  实验层  a_share/models/zoo.py + run_benchmark.py             │
│  配置生成 → Qlib workflow → mlflow runs → model_runs.csv      │
└───────┬───────────────────────────────┬──────────────────────┘
        │                               │
┌───────▼────────────────┐   ┌──────────▼──────────────────────┐
│  模型层  registry.py    │   │  评价层  SignalRecord /          │
│  LGBM/XGB/Cat/Linear    │   │  SigAnaRecord / PortAnaRecord   │
│  GRU/Transformer/MGT-DEE│   │  IC / RankIC / 成本后组合指标    │
└───────┬────────────────┘   └──────────┬──────────────────────┘
        │                               │
┌───────▼───────────────────────────────▼──────────────────────┐
│  数据层  qlib cn_data (Alpha158 / Alpha158-TS / Alpha360)      │
│  CNExchange: T+1、分档涨跌停、买卖费用、沪深京标的              │
└──────────────────────────────────────────────────────────────┘
```

## 3. 模型注册表

`a_share/models/registry.py` 是唯一扩展点。每个 `ModelSpec` 描述：

| 字段 | 含义 |
|---|---|
| `id` | 稳定标识，CLI / UI / CSV 都用它 |
| `name` / `family` / `description` | 界面展示 |
| `dataset` | `DatasetH`（截面表）或 `TSDatasetH`（时序） |
| `handler` | `Alpha158` / `Alpha360` |
| `step_len` | 时序窗口长度 |
| `model` | qlib `class` + `module_path` + `kwargs` |
| `params` | 暴露给 UI 的可调参数 |
| `references` | 论文/仓库链接 |
| `gpu` | 是否建议使用 GPU |

新增模型步骤：在 `registry.py` 增加一条 `ModelSpec` → UI 自动出现卡片 → 配置自动生成 → 训练结果自动进入对比表。若模型不是 qlib 内置类，只需把 `module_path` 指向自定义模块并实现 qlib `Model.fit/predict` 接口。

## 4. 当前模型矩阵

| 模型 | 类型 | 数据 | 作用 |
|---|---|---|---|
| LightGBM | 梯度提升树 | Alpha158 | 现有生产基线，CPU 稳定 |
| XGBoost | 梯度提升树 | Alpha158 | 经典强基线，GPU hist |
| CatBoost | 梯度提升树 | Alpha158 | 对称树 + 有序提升，自动 GPU |
| Ridge | 线性 | Alpha158 | 判断非线性是否真的有增量 |
| GRU | 循环网络 | Alpha158-TS(20 日) | 时序基线 |
| Transformer | 自注意力 | Alpha158-TS(20 日) | 前沿对照 |
| **MGT-DEE** | 混合前沿 | Alpha158-TS(20 日) | 市场引导 + 异构专家集成 |

策略可在 `topk50/drop5`、`topk30/drop3`、`topk100/drop10`、`周频 top50/drop5` 间切换，配置生成器会同步修改组合与回测频率。

## 5. 前沿模型：MGT-DEE

### 5.1 设计依据

- **MASTER（AAAI 2024）**：用市场信息引导特征选择，同时建模瞬时截面与跨时间相关；卖方复现 RankIC 10.3%，优于基线 Transformer 8.6%。
- **DEE（ICAIF 2026, arXiv:2611.12389）**：低信噪比下应在**误差层**做分散化；同族线性专家误差协方差存在下限，异构专家更优；约 20–30 个专家后边际收益趋零。
- **iTransformer / PatchTST**：显式时间 token 与轻量注意力，避免把长历史粗暴展平。
- **R&D-Agent(Q)（NeurIPS 2025）**：未来可接入自动因子/模型联合优化闭环，但当前阶段只作为路线图，不作为交易信号源。

### 5.2 结构

```
输入 X: (N, T=20, F=20)，最后一个时间戳的最后一列是标签
       │
       ├─ 市场状态 m_t = mean_N(X[:, t, :])       # 截面均值，刻画当日共同风格
       │
       ├─ MarketGate: gate = σ(W·[x_t, m_t])      # 市场状态引导的特征选择
       │
       ├─ TemporalEncoder: Patch/Positional Emb + Multihead Self-Attention
       │                   + LayerNorm + GELU FFN  # 跨时间依赖
       │
       ├─ Expert A: Linear(flatten(X))            # 低方差、线性先验
       ├─ Expert B: MLP(flatten(X))               # 中等复杂度
       └─ Expert C: Head(pooled TemporalEncoder)  # 时序 + 市场信息
                    │
              softmax(learnable logits) 加权融合
                    │
       Weighted MSE（放大多头端误差） → rank-like score
```

### 5.3 训练与预测

- 训练：5 日标签 `Ref($close,-6)/Ref($close,-1)-1`，验证集早停，IC/损失曲线写入日志。
- 设备：自动检测 CUDA；`GPU=0` 默认使用 Quadro RTX 4000；无 GPU 时回退 CPU。
- 输出：`pred.pkl` 为 qlib 标准 `pd.Series`，因此 `SignalRecord / SigAnaRecord / PortAnaRecord` 与旧系统完全兼容。
- 扩展：后续可替换 `TemporalEncoder` 为 Mamba/SSM、加入行业图/概念图分支、接入 Kronos 预训练表示，都不需要改 UI 或回测层。

### 5.4 现实预期

论文中的“+93%”常是 RankIC 从 0.014 到 0.027 的相对提升，且最强模型未必开源；独立样本外测试显示基础模型方向准确率接近抛硬币。因此本系统坚持：**同一回测口径 + 成本后指标 + 多折滚动验证**才作为升级依据。

## 6. 产物与版本

```
mlruns/<exp>/<run>/          # qlib/mlflow 原始运行产物（含 artifacts/pred.pkl）
a_share/model_runs.csv        # 跨模型统一对比表（model_id/strategy/metrics）
a_share/model_signal_index.csv  # run → 选股清单的可追溯索引
a_share/signals/<model>_<date>.csv  # 每个 run 产出的真实信号实例
a_share/config/generated/models/*.yaml  # 每次训练的可复现配置
a_share/model_logs/*.log      # 训练日志
workbench/exports/            # 信号导出与公众号文章
```

`model_runs.csv` 保留每次运行的模型 id、策略、市场、run_id、配置与日志路径，支持重复实验与审计。

### 6.1 run → 信号闭环（model_signals.py）

训练产物 `pred.pkl` 保存了测试期每日全市场打分。出票链路：

```
mlruns/<exp>/<run>/artifacts/pred.pkl
    └─> load_latest_scores()   取测试期最后一日截面打分
        └─> apply_filters()    T+1 + 分档涨跌停保守过滤
            └─> enrich_rows()  股票简称/行业/估值（离线快照）
                └─> a_share/signals/<model>_<date>.csv + model_signal_index.csv
```

CLI：`python -m a_share.model_signals list | generate --run_id <rid> | generate --all`。
工作台「模型实验室」把该链路封装为「生成信号」按钮，产出可直接跳到信号看板继续导出/生成公众号文章。

**报价口径（2026-11-29 修复）**：qlib 的 `$close` 是复权价（`原始价 × $factor`），`$volume` 是复权量（`原始量 / $factor`）。出票链路在 `to_display_quotes()` 中还原为交易所原始报价/成交量（手），写入 `$close` / `$volume`；复权值另存 `$adj_close` / `$adj_volume` 仅供审计。模型训练与回测仍使用 qlib 复权数据，口径未变。历史文件可用 `python -m a_share.repair_signal_prices --dir a_share/signals` 幂等回填。

**共识看板（2026-11-29 新增）**：`workbench/api/data.py::consensus()` 只读取 `model_signal_index.csv` 登记的模型信号，按 instrument 聚合出票数、各模型名次、平均排名与平均得分，排序为「票数 → 平均排名 → 平均得分」。工作台信号看板新增同页 Tab，展示共识矩阵、票数分布与明细，并复用现有导出/文章链路（伪文件 `__consensus__`）。共识是模型间的一致性度量，不是收益预测；高共识仍需结合成本后回测与风控判断。

**回测曲线口径（2026-11-29 修复）**：IC 序列尾部若前瞻标签尚未形成则为 NaN，接口改为 JSON `null`，前端 `svgLine()` 按空值断线，不再画成 0 的水平直线。部分历史季度/滚动运行的 `report_normal_1day.pkl` 覆盖全回测日历而预测只在测试区间，净值/回撤/换手按 IC 区间截断以剔除空仓期（净值恒为 1.0）的假直线，组合类 KPI 同步用 `qlib.contrib.evaluate.risk_analysis` 的 same-day 算法（日频 N=238）在显示区间重算，保证图表与指标一致。换手末日偏低通常是期末未再平衡，图下已标注。

**多模型实验视图（2026-11-29）**：`tuning_results.csv` / `walkforward_results.csv` 增加 `model_id` 并由 `tune.py` / `walk_forward.py` 持续写入；`workbench/api/data.py` 按 run_id → model_id 映射与名称启发回填，滚动记录按 `(model_id, fold)` 而非 `fold` 去重。工作台「调训对比」「滚动验证」支持全模型筛选、模型徽章、按模型着色、Run 深链与覆盖度卡片；调训页另列模型实验室 7 模型单次样本外基线，明确与调参变体口径不同。新增模型只需在注册表登记，即可自动出现在筛选器中。

**实验为何只覆盖一个模型 / 如何补齐（2026-11-29）**：调训变体与滚动折是「针对某个模型跑出来的实验」，不是模型固有属性。早期只对 LGBM 基线跑过实验，其余 6 个模型仅有单次基线训练。补齐要点：
- `walk_forward.fold_run_name()` 给配置/日志/mlflow 实验加 `<model_id>__` 前缀，解决多模型同名折互相覆盖；`tune.append_result()` 按磁盘表头顺序写 CSV，避免新增 `model_id` 列后列错位。
- `a_share/backfill_model_experiments.py` 从 `model_runs.csv` + 生成目录解析每个模型自己的基准配置（保留各自模型类、`DatasetH`/`TSDatasetH`、`step_len`、GPU 与标签口径），按 `--model-id` 逐模型生成指定折。`--list` 查看映射，`--all --test-quarter 2026Q4 --run` 一次性补齐。
- 工作台两视图新增 **实验覆盖矩阵**（基线/变体数/折数/状态，点击行筛选）与滚动页 **同折跨模型对比**（IC+IR，红正绿负），让"哪些模型有内容、怎么补"一眼可见。

### 6.2 训练常见故障与修复（2026-11-29）

- `Transformer.__init__() got an unexpected keyword argument 'hidden_size'`：注册表误用内部 `nn.Module` 类 `Transformer` 与参数名；改为 `TransformerModel` + `d_model`/`nhead`。已加入 kwargs 与类签名的一致性自检。
- `No module named 'qlib.tests'`：交付包遗漏 `qlib/tests/`，`backtest/report.py` 导入 `CSI300_BENCH` 需要它；已随包补齐（qlib 核心源码零改动）。
- run 指标错归属：并发训练时按全局 mtime 选 run 会串号；改为按实验名解析 experiment_id，仅在该实验内取带指标的最新 run，并用 glob `*` 匹配直属子目录。
- mlflow 3.x 文件存储竞态：qlib 异步写指标，PortAnaRecord 列举产物时可能读到尚空的指标文件，抛 `Metric 'X' is malformed. No data found.`；`run_benchmark.py` 加 shim 将瞬时空指标视为缺失而非致命错误。`walk_forward.run_fold()` 改为按 `artifacts/pred.pkl` + IC 指标判定成功，不再只看退出码（同 GRU 退出时崩溃的处理）。
- 模型出票名覆盖：未归属模型 id 的调参/滚动 run 全部落到通用名互相覆盖；`generate --all` 默认只处理能归属到注册表模型的 run。

## 7. 后续迭代路线

1. **P0（已完成）**：模型注册表、统一配置生成、GPU 信息、经典模型 + MGT-DEE、UI 模型实验室。
2. **P1**：滚动训练纳入模型实验室；一键横向对比多模型 IC 曲线；导出模型比较报告。
3. **P2**：加入图关系分支（行业/概念/共持），实现动态关系而非静态行业图。
4. **P3**：接入 Kronos 预训练表示或本地 TSFM 作为特征抽取器；必须有“明天=今天”随机游走对照。
5. **P4**：引入 R&D-Agent(Q) 风格的多智能体因子挖掘，人工审核代码和前视偏差后再进入回测。
