"""CI-гейт качества: прогон eval с детерминированными fake-бэкендами.

Упала любая метрика ниже порога -> exit 1 -> CI красный.
Пороги подобраны под эталонный golden-датасет: при регрессии поиска/ответов гейт ловит.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

THRESHOLDS = {"retrieval_recall": 0.9, "answer_hit": 0.9, "faithfulness": 0.9}


def main() -> int:
    os.environ["GT_FAKE"] = "1"
    from groundtruth.config import Settings
    from groundtruth.embed import HashEmbedder
    from groundtruth.evalset import load_golden, run_eval
    from groundtruth.llm import FakeLLM
    from groundtruth.store import DocumentStore

    with tempfile.TemporaryDirectory() as td:
        settings = Settings()
        settings.data_dir = Path(td)
        store = DocumentStore(Path(td))
        emb = HashEmbedder()
        for f in [ROOT / "docs" / "ventspec.md", ROOT / "docs" / "notes.md"]:
            store.add_document(f.stem, f.read_text(encoding="utf-8"), emb)
        report = run_eval(store, emb, FakeLLM(), load_golden(ROOT / "goldens" / "golden.json"))

    d = report.to_dict()
    print(f"eval gate: recall@k={d['retrieval_recall']} hit={d['answer_hit']} faithful={d['faithfulness']} (n={d['n']})")
    failed = {k: (d[k] < v) for k, v in THRESHOLDS.items() if d[k] < v}
    if failed:
        print(f"REGRESSION: {failed}", file=sys.stderr)
        return 1
    print("gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
