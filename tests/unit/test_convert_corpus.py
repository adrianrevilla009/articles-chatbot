import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("convert_corpus", Path(__file__).parents[2] / "scripts" / "convert_corpus.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def test_convert_maps_cleans_and_generates_ids():
    row = {"headline": "Acme & Co beats estimates", "text": "<p>First para.</p><p>Second &amp; last.</p>",
           "date": "2026-05-01 09:00", "tags": "earnings; acme", "junk": "x"}
    out = cc.convert(row, {"title": "headline", "body": "text", "published_at": "date"}, {"license": "CC0-1.0"})
    assert out["id"] == "acme-co-beats-estimates-2026-05-01"
    assert out["body"] == "First para.\n\nSecond & last."
    assert out["published_at"] == "2026-05-01T09:00:00Z" and out["tags"] == ["earnings", "acme"]
    assert "junk" not in out and "headline" not in out and out["license"] == "CC0-1.0"
