"""FastAPI-приложение GroundTruth: ingest / query / eval / traces + дашборд."""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .config import Settings
from .embed import HashEmbedder, get_embedder
from .evalset import load_golden, run_eval, save_report
from .llm import FakeLLM, LLMClient
from .observe import Tracer
from .rag import answer_question
from .store import DocumentStore

DASHBOARD = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<title>GroundTruth</title><style>
body{background:#0d1117;color:#e6edf3;font:14px/1.5 Consolas,monospace;margin:24px}
h1{font-size:20px} h2{font-size:15px;color:#8b949e}
table{border-collapse:collapse;width:100%} td,th{border:1px solid #30363d;padding:4px 8px;text-align:left}
.ok{color:#3fb950}.bad{color:#f85149}
</style></head><body>
<h1>GroundTruth — RAG с измеримым качеством</h1>
<div id="health"></div>
<h2>Спросить свой вопрос</h2>
<input id="q" placeholder="Вопрос по проиндексированным документам…" style="width:70%;padding:6px;background:#161b22;color:#e6edf3;border:1px solid #30363d">
<button onclick="ask()" style="padding:6px 12px">Задать</button>
<pre id="ans" style="white-space:pre-wrap"></pre>
<script>
function ask(){const q=document.getElementById('q').value;if(!q)return;fetch('/query',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q})}).then(r=>r.json()).then(d=>{const a=d.answer;document.getElementById('ans').textContent=a.text+'\n\nИсточники: '+a.sources.map(s=>'['+s.n+'] '+s.doc).join(', ')+'\ntrace #'+d.trace_id+' · '+a.latency_ms+' ms · '+(a.tokens??'—')+' токенов';})}
</script>
<h2>Последний eval</h2><div id="eval">—</div>
<h2>Трейсы запросов</h2><table id="traces"><tr><th>id</th><th>время</th><th>вопрос</th><th>latency</th><th>токены</th><th>источники</th></tr></table>
<script>
fetch('/health').then(r=>r.json()).then(h=>{document.getElementById('health').innerHTML=
 'статус: <span class=ok>'+h.status+'</span> · llm: '+(h.llm_ok?'<span class=ok>ok</span>':'<span class=bad>нет</span>')+
 ' · embedder: '+h.embedder+' · чанков: '+h.chunks});
fetch('/eval/latest').then(r=>r.ok?r.json():null).then(e=>{if(e)document.getElementById('eval').innerHTML=
 'recall@k: '+e.retrieval_recall+' · answer_hit: '+e.answer_hit+' · faithfulness: '+e.faithfulness+' (n='+e.n+')'});
fetch('/traces?limit=15').then(r=>r.json()).then(ts=>{const t=document.getElementById('traces');
 ts.forEach(x=>{t.insertAdjacentHTML('beforeend','<tr><td>'+x.id+'</td><td>'+x.ts+'</td><td>'+x.question+
 '</td><td>'+x.latency_ms+' ms</td><td>'+(x.tokens??'—')+'</td><td>'+x.n_sources+'</td></tr>')})});
</script></body></html>"""


class IngestIn(BaseModel):
    path: str | None = None
    text: str | None = None
    doc_id: str | None = None


class QueryIn(BaseModel):
    question: str
    k: int | None = None
    rerank: bool = False


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    store = DocumentStore(settings.data_dir)
    embedder = HashEmbedder() if settings.fake else get_embedder(settings.embedder, settings.st_model)
    llm = FakeLLM() if settings.fake else LLMClient(settings.llm_base_url, settings.llm_model, settings.llm_api_key)
    tracer = Tracer(settings.data_dir / "traces.db")
    app = FastAPI(title="GroundTruth", version="0.1.0")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "llm_ok": llm.health(),
            "llm_model": getattr(llm, "model", "fake"),
            "embedder": type(embedder).__name__,
            "chunks": len(store.chunks),
        }

    @app.post("/ingest")
    def ingest(body: IngestIn):
        if body.path:
            p = Path(body.path)
            if p.suffix.lower() == ".pdf":
                from pypdf import PdfReader

                text = "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
            else:
                text = p.read_text(encoding="utf-8")
            doc_id = body.doc_id or p.stem
        elif body.text:
            text, doc_id = body.text, body.doc_id or "inline"
        else:
            return {"error": "нужен path или text"}
        added = store.add_document(doc_id, text, embedder)
        return {"doc_id": doc_id, "chunks": len(added)}

    @app.post("/query")
    def query(body: QueryIn):
        answer = answer_question(store, embedder, llm, body.question, k=body.k or settings.k, rerank=body.rerank)
        trace_id = tracer.log(
            answer.question, answer.latency_ms, answer.tokens,
            [s.__dict__ for s in answer.sources], len(answer.text),
        )
        return {"trace_id": trace_id, "answer": answer.__dict__}

    @app.post("/eval")
    def eval_run():
        golden = load_golden(settings.golden_path)
        report = run_eval(store, embedder, llm, golden, k=settings.k)
        save_report(report, settings.data_dir / "eval_latest.json")
        return report.to_dict()

    @app.get("/eval/latest")
    def eval_latest():
        p = settings.data_dir / "eval_latest.json"
        if not p.exists():
            return {"error": "eval ещё не запускался"}
        import json

        return json.loads(p.read_text(encoding="utf-8"))

    @app.get("/traces")
    def traces(limit: int = 20):
        return tracer.list(limit)

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        return DASHBOARD

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(
        create_app(),
        host=os.environ.get("GT_HOST", "127.0.0.1"),
        port=int(os.environ.get("GT_PORT", "8100")),
    )


if __name__ == "__main__":
    main()
