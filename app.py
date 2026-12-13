from flask import Flask, render_template, jsonify, request, send_from_directory
from dotenv import load_dotenv
from groq import Groq
from pinecone import Pinecone
from src.helper import download_hugging_face_embeddings
from src.prompt import *
import os
import threading
import time


app = Flask(__name__)


load_dotenv()

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')
GROQ_API_KEY = os.environ.get('GROQ_API_KEY')

if PINECONE_API_KEY:
    os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
if GROQ_API_KEY:
    os.environ["GROQ_API_KEY"] = GROQ_API_KEY


index_name = "medical-chatbot"
DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
AVAILABLE_MODELS = [
    {
        "id": "openai/gpt-oss-20b",
        "label": "GPT-OSS 20B",
        "tier": "Fast",
        "description": "Low-latency open-weight clinical Q&A",
    },
    {
        "id": "openai/gpt-oss-120b",
        "label": "GPT-OSS 120B",
        "tier": "Deep",
        "description": "High-capacity open-weight reasoning",
    },
]
ALLOWED_MODEL_IDS = {m["id"] for m in AVAILABLE_MODELS}
if DEFAULT_MODEL not in ALLOWED_MODEL_IDS:
    AVAILABLE_MODELS.insert(
        0,
        {
            "id": DEFAULT_MODEL,
            "label": DEFAULT_MODEL,
            "tier": "Custom",
            "description": "Configured via GROQ_MODEL environment variable",
        },
    )
    ALLOWED_MODEL_IDS.add(DEFAULT_MODEL)

_init_lock = threading.Lock()
_embeddings = None
_pinecone_index = None
_groq_client = None
_warmup_state = {
    "stage": "idle",
    "error": None,
    "timings_ms": {},
}


def _ensure_clients():
    """Initialize ONNX embedder, Pinecone Index, and Groq client cleanly without import-lock races."""
    global _embeddings, _pinecone_index, _groq_client
    if _embeddings is not None and _pinecone_index is not None and _groq_client is not None:
        return _embeddings, _pinecone_index, _groq_client

    with _init_lock:
        if _embeddings is not None and _pinecone_index is not None and _groq_client is not None:
            return _embeddings, _pinecone_index, _groq_client

        try:
            if _embeddings is None:
                _warmup_state["stage"] = "loading_onnx"
                t0 = time.perf_counter()
                emb = download_hugging_face_embeddings()
                warmup_vec = emb.embed_query("warmup")
                _warmup_state["timings_ms"]["onnx_load"] = round((time.perf_counter() - t0) * 1000)
                _embeddings = emb
            else:
                warmup_vec = None

            if _pinecone_index is None:
                _warmup_state["stage"] = "connecting_pinecone"
                t1 = time.perf_counter()
                pc = Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))
                idx = pc.Index(index_name)
                if warmup_vec is not None:
                    idx.query(vector=warmup_vec, top_k=1, include_metadata=False)
                _warmup_state["timings_ms"]["pinecone_init"] = round((time.perf_counter() - t1) * 1000)
                _pinecone_index = idx

            if _groq_client is None:
                _warmup_state["stage"] = "connecting_groq"
                _groq_client = Groq(
                    api_key=os.environ.get("GROQ_API_KEY"),
                    timeout=25.0,
                )

            _warmup_state["stage"] = "ready"
            _warmup_state["error"] = None
        except Exception as exc:
            _warmup_state["stage"] = "error"
            _warmup_state["error"] = str(exc)
            raise

    return _embeddings, _pinecone_index, _groq_client


def warmup_async():
    """Start background warmup safely after worker/app import has completed."""
    threading.Thread(target=lambda: _safe_warmup(), daemon=True).start()


def _safe_warmup():
    try:
        _ensure_clients()
    except Exception:
        pass


def run_rag_query(msg: str, model_name: str = DEFAULT_MODEL, top_k: int = 3):
    """Execute direct ONNX embed -> Pinecone vector search -> Groq completion."""
    embeddings, pc_index, groq_client = _ensure_clients()

    safe_model = model_name if model_name in ALLOWED_MODEL_IDS else DEFAULT_MODEL
    try:
        safe_k = max(1, min(int(top_k), 6))
    except (TypeError, ValueError):
        safe_k = 3

    query_vec = embeddings.embed_query(msg)
    search_res = pc_index.query(vector=query_vec, top_k=safe_k, include_metadata=True)
    matches = search_res.get("matches", []) if isinstance(search_res, dict) else getattr(search_res, "matches", [])

    sources = []
    context_chunks = []
    for idx, match in enumerate(matches or [], start=1):
        meta = (match.get("metadata") if isinstance(match, dict) else getattr(match, "metadata", None)) or {}
        text = (meta.get("text") or "").strip()
        raw_source = meta.get("source") or "Medical Knowledge Base"
        file_name = os.path.basename(str(raw_source).replace("\\", "/"))
        if text:
            context_chunks.append(text)
        sources.append(
            {
                "rank": idx,
                "source": file_name,
                "path": str(raw_source),
                "excerpt": text,
            }
        )

    context_text = "\n\n".join(context_chunks)
    formatted_system = system_prompt.format(context=context_text)

    completion_kwargs = {
        "model": safe_model,
        "messages": [
            {"role": "system", "content": formatted_system},
            {"role": "user", "content": msg},
        ],
        "temperature": 0.3,
        "max_tokens": 320,
    }
    if safe_model.startswith("openai/gpt-oss"):
        completion_kwargs["reasoning_effort"] = "low"

    completion = groq_client.chat.completions.create(**completion_kwargs)
    answer = (completion.choices[0].message.content or "").strip()
    return answer, sources, safe_model, safe_k


@app.route("/")
def index():
    return render_template('chat.html')


@app.route("/health")
def health():
    ready = _embeddings is not None and _pinecone_index is not None and _groq_client is not None
    return jsonify(
        {
            "status": "ok",
            "ready": ready,
            "stage": _warmup_state["stage"],
            "error": _warmup_state["error"],
            "timings_ms": _warmup_state["timings_ms"],
        }
    ), 200


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(
        os.path.join(app.root_path, "static", "icons"),
        "medical-logo.png",
        mimetype="image/png",
    )


@app.route("/api/status", methods=["GET"])
def api_status():
    ready = _embeddings is not None and _pinecone_index is not None and _groq_client is not None
    return jsonify(
        {
            "status": "online",
            "ready": ready,
            "index_name": index_name,
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
            "embedding_dimensions": 384,
            "default_model": DEFAULT_MODEL,
            "available_models": AVAILABLE_MODELS,
            "default_top_k": 3,
        }
    )


@app.route("/api/chat", methods=["POST"])
def api_chat():
    payload = request.get_json(silent=True) or {}
    msg = (payload.get("msg") or request.form.get("msg") or "").strip()
    if not msg:
        return jsonify({"error": "Message cannot be empty."}), 400

    requested_model = payload.get("model") or DEFAULT_MODEL
    requested_k = payload.get("top_k", 3)

    started = time.perf_counter()
    try:
        answer, sources, active_model, active_k = run_rag_query(msg, requested_model, requested_k)
    except Exception as exc:
        return jsonify({"error": f"Failed to generate response: {exc}"}), 500
    elapsed_ms = round((time.perf_counter() - started) * 1000)

    return jsonify(
        {
            "answer": answer,
            "sources": sources,
            "retrieved_count": len(sources),
            "model": active_model,
            "top_k": active_k,
            "latency_ms": elapsed_ms,
        }
    )


@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = (request.form.get("msg") or request.args.get("msg") or "").strip()
    if not msg:
        return "Please enter a valid question.", 400
    answer, _, _, _ = run_rag_query(msg, DEFAULT_MODEL, 3)
    return answer


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8080))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    warmup_async()
    app.run(host="0.0.0.0", port=port, debug=debug)
