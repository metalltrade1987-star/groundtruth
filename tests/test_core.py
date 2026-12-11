"""Юнит-тесты ядра: chunking, bm25, store, hybrid, rag, eval."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from groundtruth.bm25 import BM25  # noqa: E402
from groundtruth.chunking import chunk_text  # noqa: E402
from groundtruth.embed import HashEmbedder  # noqa: E402
from groundtruth.evalset import load_golden, run_eval  # noqa: E402
from groundtruth.llm import FakeLLM  # noqa: E402
from groundtruth.rag import answer_question  # noqa: E402
from groundtruth.retrieval import hybrid_search  # noqa: E402
from groundtruth.store import DocumentStore  # noqa: E402

from conftest import DOCS, GOLDEN  # noqa: E402


def test_chunking_covers_all_sentences():
    text = "Первое предложение здесь. Второе предложение тут. Третье предложение финал."
    chunks = chunk_text(text, size=40, overlap=10)
    assert len(chunks) > 1
    joined = " ".join(chunks)
    for sent in ["Первое предложение", "Второе предложение", "Третье предложение"]:
        assert sent in joined


def test_bm25_ranks_matching_doc_first():
    bm = BM25()
    bm.fit([["клапан", "воздушный", "245645"], ["установка", "вентиляционная"]])
    top = bm.top(["клапан"], 2)
    assert top[0][0] == 0


def test_store_persistence(tmp_path):
    st = DocumentStore(tmp_path / "p")
    st.add_document("d1", "Клапан воздушный 245645-002 | 4 | шт", HashEmbedder())
    st2 = DocumentStore(tmp_path / "p")
    assert len(st2.chunks) == len(st.chunks)
    assert st2.dense_search(HashEmbedder().embed(["клапан"])[0], 1)[0][0].doc == "d1"


def test_hybrid_top1_doc(store):
    results = hybrid_search(store, HashEmbedder(), "клапан воздушный 245645 сколько штук", k=3)
    assert results, "пустая выдача"
    assert results[0].doc == "ventspec"


def test_rag_returns_citations_and_sources(store):
    answer = answer_question(store, HashEmbedder(), FakeLLM(), "Какой уровень шума для работающих установок?", k=3)
    assert answer.citations, "нет цитат"
    assert answer.sources
    assert "45" in answer.text


def test_eval_quality_thresholds(store):
    golden = load_golden(GOLDEN)
    report = run_eval(store, HashEmbedder(), FakeLLM(), golden)
    assert report.n == len(golden)
    assert report.retrieval_recall >= 0.9, report.to_dict()
    assert report.answer_hit >= 0.9, report.to_dict()
    assert report.faithfulness >= 0.9, report.to_dict()
