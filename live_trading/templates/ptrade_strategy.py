# -*- coding: utf-8 -*-
"""
PTrade 券商云端沙箱策略模板（平安证券 / 国信证券均适用）

用法：
  1. 本地运行 `python -m live_trading scan` 生成 out/broker_signals/signal.json
  2. 把本文件与 signal.json 上传到 PTrade 研究目录
  3. 在 PTrade 网页端新建策略，粘贴本文件内容，回测 -> 仿真 -> 实盘

合规说明：真实下单发生在券商云端沙箱内，本地 Python 不直连交易柜台。
注意：PTrade 不支持自定义包、任意网络访问和本地路径；只能用平台白名单库。
下方 indicator 函数已内联，避免 import 自研包。
"""
import json
import math

# -------- 参数（与 default.yaml 保持一致，可按券商环境调整） --------
MAX_POSITIONS = 5
POSITION_PCT = 0.15
COOLDOWN_SECONDS = 60
SIGNAL_FILE = "signal.json"       # 研究目录下的文件名


def _ema(values, span):
    if not values:
        return []
    alpha = 2.0 / (span + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1 - alpha) * out[-1])
    return out


def _macd_cross(closes, fast=12, slow=26, signal=9):
    if len(closes) < slow + signal + 2:
        return 0
    ef, es = _ema(closes, fast), _ema(closes, slow)
    dif = [a - b for a, b in zip(ef, es)]
    dea = _ema(dif, signal)
    if dif[-2] <= dea[-2] and dif[-1] > dea[-1]:
        return 1
    if dif[-2] >= dea[-2] and dif[-1] < dea[-1]:
        return -1
    return 0


def _kdj_cross(highs, lows, closes, n=9):
    if len(closes) < n + 3:
        return 0
    rsv = []
    for i in range(len(closes)):
        window = closes[max(0, i - n + 1):i + 1]
        hi = max(highs[max(0, i - n + 1):i + 1])
        lo = min(lows[max(0, i - n + 1):i + 1])
        rsv.append(50.0 if hi == lo else (closes[i] - lo) / (hi - lo) * 100.0)
    k, d = _ema(rsv, 3), None
    d = _ema(k, 3)
    if k[-2] <= d[-2] and k[-1] > d[-1]:
        return 1
    if k[-2] >= d[-2] and k[-1] < d[-1]:
        return -1
    return 0


def _rsi_cross(closes, n=14, oversold=30, overbought=70):
    if len(closes) < n + 2:
        return 0
    gains, losses = [], []
    for i in range(1, len(closes)):
        delta = closes[i] - closes[i - 1]
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))
    ag, al = _ema(gains, n), _ema(losses, n)
    rsi = [100.0 if l == 0 else 100.0 - 100.0 / (1.0 + g / l) for g, l in zip(ag, al)]
    if rsi[-2] < oversold and rsi[-1] >= oversold:
        return 1
    if rsi[-2] > overbought and rsi[-1] <= overbought:
        return -1
    return 0


def initialize(context):
    g.orders = []
    g.last_order = {}
    g.watchlist = []
    log.info("QuantDesk PTrade strategy initialized")


def before_trading_start(context):
    g.orders = []
    try:
        path = get_research_path() + "/" + SIGNAL_FILE
        with open(path, "r") as fh:
            payload = json.load(fh)
        for item in payload.get("orders", []):
            order = item.get("order", {})
            if order.get("signal_date") == context.current_dt.strftime("%Y-%m-%d"):
                g.orders.append(order)
        g.watchlist = sorted(set(o["symbol"] for o in g.orders))
        log.info("loaded %d signals" % len(g.orders))
    except Exception as e:
        log.warn("signal load failed: %s" % e)


def handle_data(context, data):
    for order in g.orders:
        stock = order["symbol"] + (".SH" if order["symbol"].startswith("6") else ".SZ")
        side = order.get("side")
        qty = int(order.get("quantity", 0))
        if qty <= 0:
            continue
        # 本地生成的信号已通过三周期共振；此处只做券商侧二次校验
        hist = get_history(80, "1m", ["close", "high", "low"], stock)
        closes = list(hist["close"])
        highs = list(hist["high"])
        lows = list(hist["low"])
        score = (_macd_cross(closes) + _kdj_cross(highs, lows, closes)
                 + _rsi_cross(closes))
        if side == "BUY" and score < 2:
            continue
        if side == "SELL" and score > -2:
            continue
        positions = get_positions()
        held = stock in positions
        if side == "BUY" and not held and len(positions) < MAX_POSITIONS:
            order_target_value(stock, context.portfolio.total_value * POSITION_PCT)
            g.last_order[stock] = context.current_dt
        elif side == "SELL" and held:
            order_target(stock, 0)
            g.last_order[stock] = context.current_dt
