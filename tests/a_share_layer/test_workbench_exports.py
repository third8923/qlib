"""WeChat article generation must follow the latest consensus ranking."""
from __future__ import annotations

from workbench.api import exports


def _board():
    return {
        "date": "2026-12-10",
        "multi_model": True,
        "model_ids": ["lgbm_alpha158", "xgb_alpha158", "catboost_alpha158"],
        "stocks": [
            {"rank": 1, "instrument": "SH600703", "code": "600703",
             "name": "三安光电", "industry": "电子", "board": "主板",
             "votes": 3, "$close": 7.88, "$change": 0.02, "score": 0.9},
            {"rank": 2, "instrument": "SH601231", "code": "601231",
             "name": "环旭电子", "industry": "电子", "board": "主板",
             "votes": 2, "$close": 17.07, "$change": -0.01, "score": 0.7},
            {"rank": 3, "instrument": "SH600519", "code": "600519",
             "name": "贵州茅台", "industry": "食品饮料", "board": "主板",
             "votes": 1, "$close": 1400.0, "$change": 0.0, "score": 0.1},
        ],
    }


def test_article_defaults_to_latest_consensus(monkeypatch):
    calls: list[str] = []

    def fake_consensus(date=None):
        calls.append(str(date))
        return _board()

    monkeypatch.setattr(exports.d, "consensus", fake_consensus)
    monkeypatch.setattr(exports.d, "signals", lambda: [
        {"file": "lgbm_alpha158_2026-12-04.csv", "date": "2026-12-04",
         "rows": [{"code": "600519", "name": "贵州茅台", "rank": 1}]}
    ])
    html = exports.build_article_html(None, [])
    assert calls == ["None"]
    assert "2026-12-10" in html
    assert "600703" in html
    assert "票数" in html
    # Single-vote names are not part of a "high consensus" article.
    assert "600519" not in html


def test_article_rejects_single_model_signal_day(monkeypatch):
    board = _board()
    board["multi_model"] = False
    board["model_ids"] = ["lgbm_alpha158"]
    monkeypatch.setattr(exports.d, "consensus", lambda date=None: board)
    try:
        exports.build_article_md("__consensus__", [])
    except ValueError as exc:
        assert "单模型" in str(exc)
    else:
        raise AssertionError("single-model board must not produce a consensus article")


def test_article_markdown_uses_consensus_ranking(monkeypatch):
    monkeypatch.setattr(exports.d, "consensus", lambda date=None: _board())
    md = exports.build_article_md("__consensus__", ["600703"])
    assert "| 票数 |" in md
    assert "600703" in md
    assert "601231" not in md
    assert "贵州茅台" not in md
