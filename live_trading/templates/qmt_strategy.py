# -*- coding: utf-8 -*-
"""
QMT 内置 Python 策略模板（国信证券 QMT / 平安证券 QMT 如已开通）

与 PTrade 模板相同：本地引擎只生成 signal.json，真实委托在 QMT 客户端沙箱内完成。
把本文件复制到 QMT 策略编辑器，按券商 API 版本确认 get_market_data / passorder
的调用方式后启用。切勿直接用外部 Python 进程转发订单，除非券商书面批准外接。
"""
import json
import os

ACCOUNT_ID = ""            # 填入资金账号
SIGNAL_FILE = "signal.json"
MAX_POSITIONS = 5
POSITION_PCT = 0.15


def init(context):
    context.orders = []
    context.trader = None
    log.info("QuantDesk QMT strategy initialized")


def load_signals():
    path = os.path.join(os.getcwd(), SIGNAL_FILE)
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload.get("orders", [])


def qmt_code(symbol):
    code = str(symbol).zfill(6)
    suffix = "SH" if code.startswith(("6", "9")) else ("BJ" if code.startswith("4") else "SZ")
    return code + "." + suffix


def ema(values, span):
    alpha = 2.0 / (span + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1 - alpha) * out[-1])
    return out


def macd_cross(closes):
    if len(closes) < 40:
        return 0
    dif = [a - b for a, b in zip(ema(closes, 12), ema(closes, 26))]
    dea = ema(dif, 9)
    if dif[-2] <= dea[-2] and dif[-1] > dea[-1]:
        return 1
    if dif[-2] >= dea[-2] and dif[-1] < dea[-1]:
        return -1
    return 0


def handlebar(context):
    # 券商 QMT 版本 API 差异较大：以下为示意，请在 QMT 内置编辑器中按提示补全。
    orders = load_signals()
    for item in orders:
        sig = item.get("order", {})
        code = qmt_code(sig.get("symbol", ""))
        side = sig.get("side")
        qty = int(sig.get("quantity", 0))
        if qty <= 0:
            continue
        data = get_market_data([code], ["close"], period="1m", count=80)
        closes = list(data["close"][code]) if "close" in data else []
        direction = 1 if side == "BUY" else -1
        if macd_cross(closes) * direction < 1:
            continue  # 简单二次确认；完整共振请直接信任本地 signal.json
        passorder(side, 0, ACCOUNT_ID, code, 0, 0, qty, "QuantDesk", 1, "quant_desk")
