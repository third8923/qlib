"""Article cover image for the cross-model consensus board.

The cover is rendered from data, not generated artwork: stock names, ranks,
votes and scores always match the article that is being published.  Output is
1280x720 so it works both as a 公众号封面 and as a 东方财富 article image.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from flask import Response, send_file
from PIL import Image, ImageDraw, ImageFont

from workbench import paths
from workbench.api import data as d

WIDTH, HEIGHT = 1280, 720
FONT_DIR = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
REGULAR = FONT_DIR / "msyh.ttc"
BOLD = FONT_DIR / "simhei.ttf"

BG_TOP = (10, 17, 31)
BG_BOTTOM = (18, 31, 51)
GOLD = (233, 185, 73)
BLUE = (79, 140, 255)
WHITE = (247, 250, 255)
MUTED = (150, 163, 184)
CARD = (23, 38, 60)
CARD_EDGE = (36, 56, 84)
# A股习惯：涨红跌绿
UP = (217, 0, 27)
DOWN = (10, 155, 106)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = BOLD if bold else REGULAR
    try:
        return ImageFont.truetype(str(path), size)
    except OSError:
        return ImageFont.load_default()


def _fit(draw: ImageDraw.ImageDraw, text: str, font: Any, max_width: int) -> str:
    """Truncate with an ellipsis so long industry names never overlap."""
    if draw.textbbox((0, 0), text, font=font)[2] <= max_width:
        return text
    trimmed = text
    while trimmed and draw.textbbox((0, 0), trimmed + "…", font=font)[2] > max_width:
        trimmed = trimmed[:-1]
    return trimmed + "…"


def _signed_pct(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{'+' if number > 0 else ''}{number * 100:.2f}%"


def _render(date: str, model_count: int, rows: list[dict[str, Any]]) -> Image.Image:
    img = Image.new("RGB", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(img)
    for y in range(HEIGHT):
        t = y / max(1, HEIGHT - 1)
        color = tuple(int(a + (b - a) * t) for a, b in zip(BG_TOP, BG_BOTTOM))
        draw.line([(0, y), (WIDTH, y)], fill=color)
    for x in range(0, WIDTH, 80):
        draw.line([(x, 0), (x, HEIGHT)], fill=(24, 38, 60), width=1)

    draw.text((60, 44), "QUANT DESK  ·  A股量化工作台", font=_font(19), fill=GOLD)
    draw.text((60, 78), "多模型共识  TOP 10", font=_font(52, bold=True), fill=WHITE)
    subtitle = f"{date} 信号日  ·  {model_count or '多'} 个模型  ·  高共识排名"
    draw.text((62, 158), subtitle, font=_font(22), fill=MUTED)
    draw.rounded_rectangle((60, 205, 1220, 209), radius=2, fill=GOLD)

    cols = (60, 660)
    row_h = 82
    for index, row in enumerate(rows[:10]):
        col, line = divmod(index, 5)
        x = cols[col]
        y = 224 + line * (row_h + 6)
        draw.rounded_rectangle((x, y, x + 560, y + row_h), radius=12,
                               fill=CARD, outline=CARD_EDGE, width=1)

        rank = str(row.get("rank", index + 1))
        badge_color = GOLD if index < 3 else BLUE
        draw.rounded_rectangle((x + 14, y + 12, x + 50, y + 48), radius=8, fill=badge_color)
        rank_font = _font(21, bold=True)
        rw = draw.textbbox((0, 0), rank, font=rank_font)[2]
        draw.text((x + 32 - rw / 2, y + 17), rank, font=rank_font, fill=(13, 22, 38))

        name = _fit(draw, str(row.get("name") or "—"), _font(27, bold=True), 250)
        draw.text((x + 64, y + 8), name, font=_font(27, bold=True), fill=WHITE)
        meta = f"{row.get('code', '')} · {row.get('industry') or '—'}"
        meta = _fit(draw, meta, _font(17), 300)
        draw.text((x + 65, y + 44), meta, font=_font(17), fill=MUTED)

        score = f"均分 {float(row.get('score') or 0):.4f}"
        draw.text((x + 396, y + 9), score, font=_font(18), fill=MUTED)
        draw.text((x + 396, y + 39), f"{row.get('votes', '')}票",
                  font=_font(21, bold=True), fill=GOLD)

        change = row.get("$change")
        try:
            color = UP if float(change) > 0 else (DOWN if float(change) < 0 else MUTED)
        except (TypeError, ValueError):
            color = MUTED
        change_text = _signed_pct(change)
        change_font = _font(22, bold=True)
        tw = draw.textbbox((0, 0), change_text, font=change_font)[2]
        draw.text((x + 550 - tw, y + 41), change_text, font=change_font, fill=color)

    draw.text((60, 684), "仅供量化研究，不构成投资建议", font=_font(16), fill=MUTED)
    draw.text((WIDTH - 60, 684), "QuantDesk · qlib A股量化工作台",
              font=_font(16), fill=MUTED, anchor="ra")
    return img


def build_cover(date: str | None = None, top: int = 10) -> Path:
    """Render the newest consensus top-N and save it under workbench/exports."""
    board = d.consensus(date)
    rows = board.get("stocks", [])[:top]
    if not rows:
        raise ValueError("该信号日没有可生成封面的共识信号")
    cover_date = str(board.get("date") or date or "latest")
    image = _render(cover_date, len(board.get("model_ids", [])), rows)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", cover_date)[:40]
    target = paths.EXPORTS / f"cover_consensus_{safe}.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target)
    return target


def cover_response(date: str | None = None) -> Response:
    path = build_cover(date)
    return send_file(path, mimetype="image/png", as_attachment=True,
                     download_name=path.name)
