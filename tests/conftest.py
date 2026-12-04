from pathlib import Path

import pytest

from shared.corpus import load_corpus

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def corpus():
    report = load_corpus([ROOT / "data" / "articles"])
    assert not report.errors, report.errors
    return report.articles
