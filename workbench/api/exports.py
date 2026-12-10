"""Signal export and WeChat-article generators for the workbench."""
from __future__ import annotations

import html
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Response, send_file

from a_share._core import metrics as metric_vocab

from workbench import paths
from workbench.api import data as d

EXPORT_DIR = paths.EXPORTS

#: ``(row field, column label)`` for the exported CSV/XLSX table.
FIELDS = [
    ("rank", "排名"), ("instrument", "标的"), ("code", "代码"),
    ("name", "股票简称"), ("market", "市场"), ("board", "板块"),
    ("industry", "行业"), ("score", "得分"), ("$close", "最新价"),
    ("$change", "涨跌幅"), ("turnover", "换手率(%)"),
    ("pe", "市盈率"), ("pb", "市净率"), ("float_mv", "流通市值"),
]
ARTICLE_FIELDS = ["rank", "code", "name", "industry", "board", "$close", "$change", "score"]

CONSENSUS_KEY = "__consensus__"
DAY_KEY = "__day__"

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")


# ---------------------------------------------------------------------------
# small formatters
# ---------------------------------------------------------------------------
def _safe_name(value: Any) -> str:
    return _SAFE_NAME_RE.sub("_", str(value))[:80]


def _num(value: Any, digits: int = 2) -> str:
    number = metric_vocab.as_float(value)
    return "—" if number is None else f"{number:.{digits}f}"


def _pct(value: Any, digits: int = 2) -> str:
    number = metric_vocab.as_float(value)
    return "—" if number is None else f"{number * 100:.{digits}f}%"


def _signed_pct(value: Any, digits: int = 2) -> str:
    """Positive numbers carry an explicit ``+`` for plain-text readers."""
    number = metric_vocab.as_float(value)
    if number is None:
        return "—"
    return f"{'+' if number > 0 else ''}{number * 100:.{digits}f}%"


def _mv(value: Any) -> str:
    number = metric_vocab.as_float(value)
    return "—" if number is None else f"{number / 1e8:.1f}亿"


# ---------------------------------------------------------------------------
# signal selection
# ---------------------------------------------------------------------------
def _find_signal(file: str | None) -> dict[str, Any]:
    """Resolve a ``file`` token (a name, ``__consensus__`` or ``__day__@date``).

    Articles always default to the *latest* cross-model consensus board; a bare
    single-model watchlist is only used when the caller explicitly names it.
    """
    if not file or file == CONSENSUS_KEY:
        # The board's default is the newest signal day, which during a partial
        # retrain can hold only one model.  Articles must describe a *real*
        # cross-model consensus, so if the newest day is not usable walk the
        # available dates newest-first and pick the first qualifying board.
        def _qualify(candidate: dict[str, Any]) -> list[dict[str, Any]]:
            if len(candidate.get("model_ids", [])) < 2 or candidate.get("multi_model") is False:
                return []
            return [r for r in candidate.get("stocks", [])
                    if int(r.get("votes") or 0) >= 2]

        board = d.consensus()
        rows = _qualify(board)
        if not rows:
            for day in board.get("dates") or []:
                if day == board.get("date"):
                    continue
                candidate = d.consensus(day)
                found = _qualify(candidate)
                if found:
                    board, rows = candidate, found
                    break
        if not rows:
            if board.get("multi_model") is False or len(board.get("model_ids", [])) < 2:
                raise ValueError("最新信号日只有单模型信号，尚未形成多模型共识；请先重训全部模型")
            raise ValueError("尚无多模型共同入选的信号，无法生成共识文章")
        return {
            "file": CONSENSUS_KEY,
            "date": board.get("date", ""),
            "count": len(rows),
            "rows": rows,
            "model_count": len(board.get("model_ids", [])),
            "profile_date": rows[0].get("snapshot_date", ""),
        }
    if file == DAY_KEY or (isinstance(file, str) and file.startswith(DAY_KEY + "@")):
        day_date = file.split("@", 1)[1] if "@" in str(file) else None
        day = d.signals_day(day_date)
        rows = day.get("stocks", [])
        if not rows:
            raise ValueError("该信号日没有可导出的信号")
        return {
            "file": file,
            "date": day.get("date", ""),
            "count": len(rows),
            "rows": rows,
            "profile_date": rows[0].get("snapshot_date", ""),
        }

    sigs = d.signals()
    if not sigs:
        raise ValueError("尚未生成信号清单")
    if not file:
        return sigs[0]
    for signal in sigs:
        if signal["file"] == file:
            return signal
    raise ValueError(f"信号文件不存在: {file}")


def _rows(file: str | None, codes: list[str] | None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    signal = _find_signal(file)
    rows = signal.get("rows", [])
    wanted = {str(c).strip() for c in (codes or []) if str(c).strip()}
    if wanted:
        rows = [r for r in rows
                if str(r.get("instrument", "")) in wanted or str(r.get("code", "")) in wanted]
    if not rows:
        raise ValueError("没有选中任何信号")
    return signal, rows


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------
def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    data: list[dict[str, str]] = []
    for row in rows:
        item: dict[str, str] = {}
        for key, label in FIELDS:
            value = row.get(key, "")
            if key == "$change":
                item[label] = _pct(value)
            elif key == "$close":
                item[label] = _num(value, 3)
            elif key == "score":
                item[label] = _num(value, 4)
            elif key in ("turnover", "pe", "pb"):
                item[label] = _num(value) if str(value).strip() else "—"
            elif key == "float_mv":
                item[label] = _mv(value)
            else:
                item[label] = str(value) if value is not None else ""
        data.append(item)
    return pd.DataFrame(data, columns=[label for _, label in FIELDS])


def _write_xlsx(frame: pd.DataFrame, path: Path) -> None:
    frame.to_excel(path, index=False, engine="openpyxl")
    from openpyxl import load_workbook

    workbook = load_workbook(path)
    sheet = workbook.active
    for index, column in enumerate(sheet.columns, 1):
        width = max(len(str(cell.value or "")) for cell in column) + 2
        letter = sheet.cell(row=1, column=index).column_letter
        sheet.column_dimensions[letter].width = min(max(width, 10), 28)
    workbook.save(path)


def export_signals(file: str | None, codes: list[str] | None, fmt: str = "csv") -> dict[str, Any]:
    """Write selected signals to CSV or XLSX and return a download descriptor."""
    signal, rows = _rows(file, codes)
    fmt = (fmt or "csv").lower()
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"signals_{_safe_name(signal['date'])}_{len(rows)}rows_{stamp}"
    frame = _frame(rows)

    if fmt == "csv":
        name = base + ".csv"
        frame.to_csv(EXPORT_DIR / name, index=False, encoding="utf-8-sig")
    elif fmt in ("xlsx", "excel"):
        name = base + ".xlsx"
        _write_xlsx(frame, EXPORT_DIR / name)
    else:
        raise ValueError(f"不支持的导出格式: {fmt}")

    return {
        "name": name,
        "download_url": f"/api/exports/download/{name}",
        "rows": len(rows),
        "date": signal["date"],
    }


def download_export(name: str):
    safe = Path(name).name
    path = EXPORT_DIR / safe
    if not path.exists():
        raise FileNotFoundError(safe)
    return send_file(path, as_attachment=True, download_name=safe)


# ---------------------------------------------------------------------------
# article
# ---------------------------------------------------------------------------
def _metrics() -> dict[str, Any]:
    try:
        return (d.overview().get("latest_run") or {}).get("metrics", {})
    except Exception:  # noqa: BLE001 - article should still render without metrics
        return {}


def _article_copy(file: str | None, row_count: int, signal: dict[str, Any]) -> dict[str, str]:
    """Title and prose that differ per signal source."""
    date = signal["date"]
    if file == CONSENSUS_KEY:
        model_count = int(signal.get("model_count") or 0)
        return {
            "title": f"【多模型共识】{date} A股高共识 {row_count} 只",
            "model_desc": f"最新信号日多模型共识 · {model_count or '多'} 个模型 · Alpha158/TS + 5 日标签",
            "method_desc": (
                f"以最新信号日 {date} 为准，{model_count or '多'} 个模型各自独立打分出票；"
                "取至少 2 个模型共同入选的标的，按共识票数优先、跨模型平均排名次之排序，"
                "表格同时展示票数与各模型名次。红涨绿跌遵循 A 股习惯。"
            ),
        }
    if str(file or "").startswith(DAY_KEY):
        return {
            "title": f"【量化信号】{date} A股全部信号 {row_count} 只",
            "model_desc": "多模型当日全部信号 · Alpha158/TS + 5 日标签",
            "method_desc": (
                "同一信号日全部模型榜单并集，保留每个模型的名次与得分，按入选模型数与平均排名排序；"
                "红涨绿跌遵循 A 股习惯。"
            ),
        }
    return {
        "title": f"【量化信号】{date} A股精选 {row_count} 只",
        "model_desc": "LightGBM + Alpha158 + 5 日标签",
        "method_desc": (
            "横截面 Alpha158 因子，LightGBM 打分，5 日前瞻收益标签，截面 rank 归一化；"
            "已过滤停牌与接近涨跌停个股。红涨绿跌遵循 A 股习惯。"
        ),
    }


def _context(file: str | None, codes: list[str] | None) -> dict[str, Any]:
    signal, rows = _rows(file, codes)
    return {
        "sig": signal,
        "rows": rows,
        "m": _metrics(),
        **_article_copy(file, len(rows), signal),
    }


def _metric_pairs(metrics: dict[str, Any]) -> list[tuple[str, str]]:
    return [
        ("IC", _num(metrics.get("IC"), 4)),
        ("Rank IC", _num(metrics.get("Rank IC"), 4)),
        ("ICIR", _num(metrics.get("ICIR"), 3)),
        ("含成本超额年化", _pct(metrics.get(metric_vocab.EXCESS_ANNUAL_RETURN))),
        ("含成本 IR", _num(metrics.get(metric_vocab.EXCESS_IR), 2)),
        ("超额最大回撤", _pct(metrics.get(metric_vocab.EXCESS_MAX_DD))),
    ]


def _change_color(value: Any) -> str:
    number = metric_vocab.as_float(value) or 0.0
    return "#d9001b" if number > 0 else ("#0a9b6a" if number < 0 else "#666")


_HTML_SHELL = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
body{margin:0;background:#f5f6f8;color:#222;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;line-height:1.7}
.bar{position:sticky;top:0;z-index:9;background:#111827;color:#fff;padding:10px 16px;text-align:center}
.bar button{background:#4f8cff;border:0;color:#fff;border-radius:6px;padding:8px 18px;font-size:14px;cursor:pointer}
.bar button.alt{background:#e9b949;color:#1f2d3d;margin-left:6px}
.bar a{display:inline-block;margin-left:6px;background:#fff;color:#111827;border-radius:6px;padding:8px 18px;font-size:14px;text-decoration:none}
.wrap{max-width:677px;margin:18px auto;background:#fff;padding:26px 22px;box-shadow:0 2px 12px rgba(0,0,0,.06)}
.empanel{max-width:677px;margin:0 auto 18px;background:#fff;padding:12px 22px;font-size:12px;color:#5b6676}
.empanel summary{cursor:pointer;font-weight:600;color:#1f2d3d}
.empanel textarea{width:100%;box-sizing:border-box;margin-top:10px;padding:10px;font-size:12px;line-height:1.6;border:1px solid #dfe5ee;border-radius:6px;font-family:inherit;resize:vertical}
.kicker{color:#4f8cff;font-size:12px;letter-spacing:2px;font-weight:700}
h1{font-size:23px;margin:8px 0 6px;line-height:1.4}
.meta{color:#888;font-size:12px;margin:0 0 18px}
.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:16px 0 22px}
.metric{background:#f7f9fc;border:1px solid #e8edf5;border-radius:8px;padding:9px 10px}
.metric span{display:block;color:#8a94a6;font-size:11px}
.metric b{display:block;color:#1f2d3d;font-size:16px;margin-top:2px}
h2{font-size:17px;margin:24px 0 10px;padding-left:9px;border-left:3px solid #4f8cff}
table{width:100%;border-collapse:collapse;font-size:12px}
th,td{border:1px solid #e5e9f0;padding:7px 5px;text-align:center}
th{background:#f3f6fa;color:#5b6676;font-weight:600}
td:nth-child(3),td:nth-child(4){text-align:left}
.note{margin-top:20px;padding:12px 14px;background:#fff8e6;border-left:3px solid #e9b949;color:#6b5b2e;font-size:12px;border-radius:4px}
.foot{margin-top:22px;text-align:center;color:#aaa;font-size:11px}
@media(max-width:600px){.metrics{grid-template-columns:repeat(2,1fr)}table{font-size:11px}}
</style></head><body>
<div class="bar"><button onclick="copyAll()">复制全文（公众号）</button><button class="alt" onclick="copyEM()">复制东方财富版</button><a href="/api/signals/article/cover.png" download>下载封面图（Top10）</a></div>
<div class="wrap" id="article">__BODY__</div>
<details class="empanel"><summary>东方财富版纯文本预览（表格已转为逐行清单，避免粘贴错位）</summary><textarea id="emText" rows="18" readonly></textarea></details>
<script>
const EM_TEXT = __EM_JSON__;
document.getElementById('emText').value = EM_TEXT;
function copyAll(){
  var el=document.getElementById('article');
  var range=document.createRange();range.selectNodeContents(el);
  var sel=window.getSelection();sel.removeAllRanges();sel.addRange(range);
  try{document.execCommand('copy');alert('已复制，可直接粘贴到公众号编辑器');}
  catch(e){alert('复制失败，请手动 Ctrl+A / Ctrl+C');}
  sel.removeAllRanges();
}
function copyEM(){
  var ta=document.getElementById('emText');
  function fallback(){
    ta.focus();ta.select();
    try{document.execCommand('copy');alert('已复制东方财富纯文本版，直接粘贴即可');}
    catch(e){alert('复制失败，请在下方文本框中手动全选复制');}
  }
  if(navigator.clipboard && navigator.clipboard.writeText){
    navigator.clipboard.writeText(EM_TEXT).then(
      function(){alert('已复制东方财富纯文本版，直接粘贴即可');}, fallback);
  }else{fallback();}
}
</script></body></html>"""


def _article_body(ctx: dict[str, Any]) -> str:
    signal, rows, metrics = ctx["sig"], ctx["rows"], ctx["m"]
    metric_html = "".join(
        f'<div class="metric"><span>{html.escape(k)}</span><b>{html.escape(v)}</b></div>'
        for k, v in _metric_pairs(metrics)
    )
    consensus_rows = signal.get("file") == CONSENSUS_KEY
    table_rows = []
    for row in rows:
        cells = [
            html.escape(str(row.get("rank", ""))),
            html.escape(str(row.get("code", ""))),
            html.escape(str(row.get("name", ""))),
            html.escape(str(row.get("industry", ""))),
            html.escape(str(row.get("board", ""))),
        ]
        if consensus_rows:
            cells.append(html.escape(str(row.get("votes", ""))))
        cells += [
            _num(row.get("$close"), 3),
            f'<span style="color:{_change_color(row.get("$change"))}">'
            f'{_pct(row.get("$change"))}</span>',
            _num(row.get("score"), 4),
        ]
        table_rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    if consensus_rows:
        header = ("<tr><th>#</th><th>代码</th><th>简称</th><th>行业</th><th>板块</th>"
                  "<th>票数</th><th>最新价</th><th>涨跌幅</th><th>均分</th></tr>")
    else:
        header = ("<tr><th>#</th><th>代码</th><th>简称</th><th>行业</th><th>板块</th>"
                  "<th>最新价</th><th>涨跌幅</th><th>得分</th></tr>")

    return f"""
<div class="kicker">QUANT DESK · 量化信号</div>
<h1>{html.escape(ctx['title'])}</h1>
<p class="meta">信号日期：{html.escape(str(signal['date']))}　|　入选 {len(rows)} 只　|　模型：{html.escape(ctx['model_desc'])}</p>
<div class="metrics">{metric_html}</div>
<h2>{'高共识排名' if consensus_rows else '入选清单'}</h2>
<table><thead>{header}</thead><tbody>{''.join(table_rows)}</tbody></table>
<div class="note">
  <b>方法与口径</b>：{html.escape(ctx['method_desc'])}<br>
  <b>风险提示</b>：单季度样本年化指标会被放大，不可外推为长期收益预期；行业/估值/换手率为资料快照（{html.escape(str(signal.get('profile_date') or '随数据包生成'))}），并非信号日截面值。本文仅供量化研究，不构成任何投资建议。
</div>
<div class="foot">QuantDesk · qlib A股量化工作台</div>
"""


def build_article_html(file: str | None, codes: list[str] | None) -> str:
    ctx = _context(file, codes)
    em_text = _article_em_text(ctx)
    # JSON keeps newlines/quotes intact; escape closing tags so the string
    # cannot terminate the surrounding <script> block.
    em_json = json.dumps(em_text, ensure_ascii=False).replace("</", "<\\/")
    return (_HTML_SHELL
            .replace("__TITLE__", html.escape(ctx["title"]))
            .replace("__BODY__", _article_body(ctx))
            .replace("__EM_JSON__", em_json))


def build_article_md(file: str | None, codes: list[str] | None) -> str:
    ctx = _context(file, codes)
    signal, rows, metrics = ctx["sig"], ctx["rows"], ctx["m"]
    lines = [
        f"# {ctx['title']}",
        "",
        f"> 信号日期：{signal['date']}　|　入选 {len(rows)} 只　|　模型：{ctx['model_desc']}",
        "",
        "## 策略表现快照",
        "",
        "| 指标 | 数值 |",
        "|---|---:|",
    ]
    lines += [f"| {k} | {v} |" for k, v in _metric_pairs(metrics)]
    consensus_rows = signal.get("file") == CONSENSUS_KEY
    if consensus_rows:
        lines += ["", "## 高共识排名", "",
                  "| # | 代码 | 简称 | 行业 | 板块 | 票数 | 最新价 | 涨跌幅 | 均分 |",
                  "|---:|---|---|---|---|---:|---:|---:|---:|"]
        for row in rows:
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row.get("rank", ""), row.get("code", ""), row.get("name", ""),
                row.get("industry", ""), row.get("board", ""), row.get("votes", ""),
                _num(row.get("$close"), 3), _pct(row.get("$change")),
                _num(row.get("score"), 4),
            ))
    else:
        lines += ["", "## 入选清单", "",
                  "| # | 代码 | 简称 | 行业 | 板块 | 最新价 | 涨跌幅 | 得分 |",
                  "|---:|---|---|---|---|---:|---:|---:|"]
        for row in rows:
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row.get("rank", ""), row.get("code", ""), row.get("name", ""),
                row.get("industry", ""), row.get("board", ""),
                _num(row.get("$close"), 3), _pct(row.get("$change")),
                _num(row.get("score"), 4),
            ))
    lines += [
        "", "---", "",
        f"**方法与口径**：{ctx['method_desc']}",
        "",
        f"**风险提示**：单季度样本年化指标会被放大，不可外推为长期收益预期；"
        f"行业/估值/换手率为资料快照（{signal.get('profile_date', '')}），并非信号日截面值。"
        f"本文仅供量化研究，不构成任何投资建议。",
        "",
        "*QuantDesk · qlib A股量化工作台*", "",
    ]
    return "\n".join(lines)


def _article_em_text(ctx: dict[str, Any]) -> str:
    """Plain text for 东方财富: one stock per line, no tables or tab stops.

    The 东方财富 editor strips HTML tables and turns Markdown pipes into
    ragged columns.  Full-width ``｜`` separators plus one line per stock keep
    the pasted result aligned without relying on monospace fonts.
    """
    signal, rows = ctx["sig"], ctx["rows"]
    consensus_rows = signal.get("file") == CONSENSUS_KEY
    lines = [
        ctx["title"],
        "",
        f"信号日期：{signal['date']}　入选 {len(rows)} 只　模型：{ctx['model_desc']}",
        "",
        "策略表现快照",
    ]
    lines += [f"{k}：{v}" for k, v in _metric_pairs(ctx["m"])]
    lines += ["", "高共识排名（票数优先、平均名次次之）"
              if consensus_rows else "入选清单", ""]
    for row in rows:
        parts = [
            f"{row.get('rank', '')}、{row.get('name', '')}（{row.get('code', '')}）",
            str(row.get("industry") or "—"),
            str(row.get("board") or "—"),
        ]
        if consensus_rows:
            parts.append(f"{row.get('votes', '')}票")
        parts += [
            f"现价{_num(row.get('$close'), 3)}元",
            f"涨跌{_signed_pct(row.get('$change'))}",
            f"得分{_num(row.get('score'), 4)}",
        ]
        lines.append("｜".join(parts))
    lines += [
        "", f"方法与口径：{ctx['method_desc']}",
        "风险提示：单季度样本年化指标会被放大，不可外推为长期收益预期；"
        f"行业/估值/换手率为资料快照（{signal.get('profile_date') or '随数据包生成'}），"
        "并非信号日截面值。本文仅供量化研究，不构成任何投资建议。",
        "", "QuantDesk · qlib A股量化工作台",
    ]
    return "\n".join(lines)


def build_article_em(file: str | None, codes: list[str] | None) -> str:
    return _article_em_text(_context(file, codes))


def article_response(file: str | None, codes_str: str, fmt: str = "html") -> Response:
    codes = [x.strip() for x in (codes_str or "").split(",") if x.strip()]
    fmt = (fmt or "html").lower()
    signal, rows = _rows(file, codes)
    if fmt == "md":
        name = f"article_{_safe_name(signal['date'])}_{len(rows)}.md"
        return Response(
            build_article_md(file, codes),
            mimetype="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )
    if fmt == "html":
        return Response(build_article_html(file, codes), mimetype="text/html; charset=utf-8")
    if fmt in ("em", "eastmoney", "txt"):
        name = f"article_{_safe_name(signal['date'])}_{len(rows)}_eastmoney.txt"
        return Response(
            build_article_em(file, codes),
            mimetype="text/plain",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )
    raise ValueError(f"不支持的文章格式: {fmt}")
