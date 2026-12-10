"""Tests for the YAML helpers.

The generated workflow configs must preserve anchors and comments, because qlib
workflows are hand-edited YAML files.  A plain ``yaml.dump`` would flatten the
``&market``/``*market`` aliases and rewrite every quote style.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from a_share._core import yamlio

ANCHORED = """\
# A comment that must survive.
market: &market csi300
benchmark: &benchmark SH000300
data_handler_config:
  instruments: *market
  label:
  - Ref($close, -6)/Ref($close, -1) - 1
"""


def test_roundtrip_preserves_anchors_and_aliases(tmp_path: Path):
    doc = yamlio.load_config_text(ANCHORED)
    out = yamlio.dump_config_file(doc, tmp_path / "out.yaml")
    text = out.read_text(encoding="utf-8")
    assert "&market csi300" in text
    assert "*market" in text
    assert "# A comment that must survive." in text


def test_roundtrip_preserves_quotes_on_disk(tmp_path: Path):
    doc = yamlio.load_config_text("a: '2012-01-01'\nb: 2012-01-01\n")
    out = yamlio.dump_config_file(doc, tmp_path / "quotes.yaml")
    text = out.read_text(encoding="utf-8")
    assert "'2012-01-01'" in text
    assert "b: 2012-01-01" in text.replace("'2012-01-01'", "")


def test_dump_creates_missing_parent_directories(tmp_path: Path):
    doc = yamlio.load_config_text("a: 1\n")
    out = yamlio.dump_config_file(doc, tmp_path / "deep" / "nested" / "conf.yaml")
    assert out.exists()


def test_load_config_file_roundtrip(tmp_path: Path):
    source = tmp_path / "source.yaml"
    source.write_text(ANCHORED, encoding="utf-8")
    doc = yamlio.load_config_file(source)
    assert doc["market"] == "csi300"
    assert doc["data_handler_config"]["instruments"] == "csi300"


def test_load_safe_returns_default_for_missing_file(tmp_path: Path):
    assert yamlio.load_safe(tmp_path / "absent.yaml") == {}
    assert yamlio.load_safe(tmp_path / "absent.yaml", default={"x": 1}) == {"x": 1}


def test_load_safe_reads_plain_yaml(tmp_path: Path):
    path = tmp_path / "policy.yaml"
    path.write_text("quarterly: true\nmin_new_days: 20\n", encoding="utf-8")
    assert yamlio.load_safe(path) == {"quarterly": True, "min_new_days": 20}


def test_load_safe_raises_on_malformed_yaml(tmp_path: Path):
    path = tmp_path / "broken.yaml"
    path.write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(Exception):
        yamlio.load_safe(path)
