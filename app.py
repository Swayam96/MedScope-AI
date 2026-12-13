from flask import Flask, render_template, jsonify, request, send_from_directory
from src.helper import download_hugging_face_embeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from src.prompt import *
import os
import time


app = Flask(__name__)


load_dotenv()

PINECONE_API_KEY = os.environ.get('PINECONE_API_KEY')
GROQ_API_KEY = os.environ.get('GROQ_API_KEY')

if PINECONE_API_KEY:
    os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
if GROQ_API_KEY:
    os.environ["GROQ_API_KEY"] = GROQ_API_KEY


embeddings = download_hugging_face_embeddings()

index_name = "medical-chatbot"
# Connect to existing Pinecone index populated via store_index.py
docsearch = PineconeVectorStore.from_existing_index(
    index_name=index_name,
    embedding=embeddings
)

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
    {
        "id": "qwen/qwen3.8-27b",
        "label": "Qwen 3.8 27B",
        "tier": "Balanced",
        "description": "Balanced open-source medical synthesis",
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

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

_chain_cache = {}


def get_rag_chain(model_name: str = DEFAULT_MODEL, top_k: int = 3):
    """Return a cached RAG chain for the validated model and retrieval depth."""
    safe_model = model_name if model_name in ALLOWED_MODEL_IDS else DEFAULT_MODEL
    try:
        safe_k = max(1, min(int(top_k), 6))
    except (TypeError, ValueError):
        safe_k = 3

    cache_key = (safe_model, safe_k)
    if cache_key not in _chain_cache:
        retriever = docsearch.as_retriever(
            search_type="similarity",
            search_kwargs={"k": safe_k},
        )
        llm = ChatGroq(model=safe_model, temperature=0.3)
        qa_chain = create_stuff_documents_chain(llm, prompt)
        _chain_cache[cache_key] = create_retrieval_chain(retriever, qa_chain)
    return _chain_cache[cache_key], safe_model, safe_k


# Warm default chain on startup
rag_chain, _, _ = get_rag_chain(DEFAULT_MODEL, 3)


def format_sources(context_docs):
    """Serialize retrieved LangChain Document objects into JSON-friendly citations."""
    sources = []
    for idx, doc in enumerate(context_docs or [], start=1):
        meta = getattr(doc, "metadata", {}) or {}
        raw_source = meta.get("source") or "Medical Knowledge Base"
        file_name = os.path.basename(str(raw_source).replace("\\", "/"))
        content = getattr(doc, "page_content", "") or ""
        sources.append(
            {
                "rank": idx,
                "source": file_name,
                "path": str(raw_source),
                "excerpt": content.strip(),
            }
        )
    return sources


@app.route("/")
def index():
    return render_template('chat.html')


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(
        os.path.join(app.root_path, "static", "icons"),
        "medical-logo.png",
        mimetype="image/png",
    )


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify(
        {
            "status": "online",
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

    chain, active_model, active_k = get_rag_chain(requested_model, requested_k)
    started = time.perf_counter()
    try:
        response = chain.invoke({"input": msg})
    except Exception as exc:
        return jsonify({"error": f"Failed to generate response: {exc}"}), 500
    elapsed_ms = round((time.perf_counter() - started) * 1000)

    sources = format_sources(response.get("context"))
    return jsonify(
        {
            "answer": str(response.get("answer", "")).strip(),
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
    print(msg)
    response = rag_chain.invoke({"input": msg})
    answer = str(response["answer"])
    print("Response : ", answer)
    return answer


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 8080))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
