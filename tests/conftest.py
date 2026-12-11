import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from groundtruth.config import Settings  # noqa: E402
from groundtruth.embed import HashEmbedder  # noqa: E402
from groundtruth.store import DocumentStore  # noqa: E402

DOCS = ROOT / "docs"
GOLDEN = ROOT / "goldens" / "golden.json"


@pytest.fixture()
def settings(tmp_path):
    s = Settings()
    s.data_dir = tmp_path
    s.fake = True
    return s


@pytest.fixture()
def store(tmp_path):
    st = DocumentStore(tmp_path / "index_store")
    emb = HashEmbedder()
    for f in [DOCS / "ventspec.md", DOCS / "notes.md"]:
        st.add_document(f.stem, f.read_text(encoding="utf-8"), emb)
    return st
