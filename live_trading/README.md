# QuantDesk 实时交易子系统（feature/live-trading 分支）

本子系统把已有的**多模型高共识选股信号**接到分时行情上，用可配置的多周期技术指标共振确认买卖点，再经风控后交给券商适配层执行。

## 一、设计原则

1. **信号源不重复造轮子**：候选股票来自工作台的 `consensus()` 共识榜，按票数/票数比例过滤。
2. **多周期共振才确认**：MACD / KDJ / RSI 的每个规则都要在指定周期（如 1m、5m、15m、60m）同时出现金叉/死叉，且每条规则至少覆盖 `min_periods`（默认 3）个周期。
3. **券商合规优先**：2026 年程序化交易新规下，普通投资者的策略应运行在券商管控的 QMT/PTrade 沙箱内。本系统默认只生成本地信号文件，由券商侧策略下单；外部 Python 直连 miniQMT 属于受限的“外接”模式，默认关闭。
4. **默认模拟盘**：`broker.profile: paper`，不连接任何真实资金账号。
5. **全配置化**：周期组合、指标参数、券商档案、风控阈值都在 YAML 中，不需要改代码。

## 二、目录结构

| 路径 | 说明 |
| --- | --- |
| `live_trading/config/default.yaml` | 主配置：信号过滤、周期共振规则、券商、风控、执行 |
| `live_trading/config/brokers.yaml` | 券商档案：平安证券、国信证券的 PTrade/QMT 通道 |
| `live_trading/signals.py` | 读取共识榜/CSV，归一化股票代码 |
| `live_trading/datafeed.py` | AKShare 分时数据源 + 本地缓存 + 合成数据源 |
| `live_trading/indicators.py` | MACD / KDJ / RSI 计算与金叉死叉判定 |
| `live_trading/resonance.py` | 多周期共振规则引擎 |
| `live_trading/risk.py` | 本地账本、T+1、仓位/涨跌停/ST/北交所/频率限制 |
| `live_trading/broker/` | paper / sandbox-export / QMT-direct 适配器 |
| `live_trading/templates/` | PTrade、QMT 券商沙箱策略模板 |
| `live_trading/engine.py` | 从候选到订单的完整编排 |
| `tests/live_trading/` | 8 个单元测试 |

## 三、快速开始

```bash
# 演示：合成行情 + 模拟盘，最后一个 bar 会触发三周期金叉并生成买单
python -m live_trading demo

# 查看券商档案
python -m live_trading brokers

# 扫描一次真实共识信号（默认模拟盘，只打印不自动循环）
python -m live_trading scan

# 盘中循环
python -m live_trading loop
```

真实分时行情需要安装 AKShare：

```bash
pip install akshare
```

## 四、多周期共振配置

`default.yaml` 中的 `resonance` 段：

```yaml
resonance:
  min_periods: 3
  buy:
    require_all_rules: true
    rules:
      - indicator: macd
        periods: [1, 5, 60]
        direction: golden
      - indicator: kdj
        periods: [1, 5, 15]
        direction: golden
      - indicator: rsi
        periods: [5, 15, 60]
        direction: golden
```

- `min_periods: 3` 是硬下限：任何规则声明的周期少于 3 个永远不会通过。
- `require_all_rules: true` 表示三条规则必须**全部**通过；改为 `false` 并配合 `any_rule` 可放宽为任一规则通过。
- 卖出规则同理，默认 MACD 1/5/60 + KDJ 1/5 死叉；止损止盈优先级更高，会直接触发卖出。

支持的周期：`1, 5, 15, 30, 60`。AKShare 的 1 分钟历史通常只有最近几个交易日，本系统会把抓取到的分钟 bar 缓存到 `live_trading/.cache/` 持续积累。

## 五、券商接入

### 平安证券

- **推荐**：PTrade 云端策略（`profile: ping_an_ptrade`）。本地生成 `out/broker_signals/signal.json`，把该文件和 `templates/ptrade_strategy.py` 上传到 PTrade 研究目录，策略在券商云端沙箱执行下单。
- 备选：QMT（`profile: ping_an_qmt`），需先向客户经理确认是否已开放 QMT 权限。

### 国信证券

- **推荐**：QMT 内置策略（`profile: guoxin_qmt`），完整 XtQuant Python API，适合本地终端内运行。
- 备选：PTrade（`profile: guoxin_ptrade`），适合不长期开机的场景。

开通要点（两家均适用）：

1. 账户需在券商量化白名单内，风险测评通常要求 C4 及以上；
2. 多数券商要求近 20 个交易日日均资产 10 万～50 万，具体以券商政策为准；
3. 需签署程序化交易风险揭示书并完成交易所报备；
4. 先用仿真盘跑通，再切小资金实盘。

切换券商档案：

```yaml
broker:
  profile: guoxin_qmt    # 或 ping_an_ptrade / guoxin_ptrade / paper
  dry_run: true
```

## 六、关于外部直连 QMT

`broker/qmt.py` 提供了 `xtquant` 直连适配器，但默认禁用。启用必须同时满足：

```yaml
broker:
  allow_external_qmt: true
  profile: external_qmt
```

并且你已经取得券商对“外接”模式的书面许可。未经许可不要把本地生成的订单直接转发到 miniQMT 柜台。

## 七、风控

- T+1：当日买入的股份当日不可卖；
- 仓位：`max_positions`、`position_pct`、`max_order_value`；
- 价格：涨跌停边界校验、ST/北交所过滤；
- 频率：同一标的 `order_cooldown_seconds` 秒冷却；
- 止损止盈：`stop_loss_pct: -0.05`、`take_profit_pct: 0.08`，优先于技术信号。

## 八、测试

```bash
python -m pytest tests/live_trading -q
```

当前覆盖：指标帧与交叉、三周期共振（含最少周期硬约束）、引擎买入→T+1 拒绝→次日卖出、ST 过滤。

## 九、风险提示

多模型共识 + 多周期共振只是**信号过滤**，不保证盈利。分钟级数据受厂商历史长度、复权基准和流控影响；实盘前请用券商仿真环境完整验证，并从极小资金开始。
