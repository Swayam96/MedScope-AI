import os
import shutil
import tempfile
import urllib.request
from typing import List

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


HF_BASE_URL = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main"
DEFAULT_CACHE_DIR = os.path.join(tempfile.gettempdir(), "medscope_minilm_onnx")


class MiniLMOnnxEmbeddings:
    """Lightweight CPU-only ONNX embedder compatible with all-MiniLM-L6-v2 (384 dims)."""

    def __init__(
        self,
        model_file: str = "onnx/model_quint8_avx2.onnx",
        cache_dir: str = DEFAULT_CACHE_DIR,
        max_length: int = 256,
    ):
        self.model_file = model_file
        self.cache_dir = cache_dir
        self.max_length = max_length
        self._tokenizer = None
        self._session = None
        self._input_names = set()

    def _ensure_file(self, rel_path: str, timeout: int = 25) -> str:
        os.makedirs(self.cache_dir, exist_ok=True)
        local_name = os.path.basename(rel_path)
        dest_path = os.path.join(self.cache_dir, local_name)
        if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
            return dest_path

        url = f"{HF_BASE_URL}/{rel_path}"
        tmp_path = f"{dest_path}.tmp.{os.getpid()}"
        req = urllib.request.Request(url, headers={"User-Agent": "MedScope-AI/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out:
            shutil.copyfileobj(resp, out)
        os.replace(tmp_path, dest_path)
        return dest_path

    def _load(self):
        if self._session is not None:
            return
        tok_path = self._ensure_file("tokenizer.json")
        try:
            model_path = self._ensure_file(self.model_file)
        except Exception:
            model_path = self._ensure_file("onnx/model.onnx")

        tokenizer = Tokenizer.from_file(tok_path)
        tokenizer.enable_truncation(max_length=self.max_length)
        tokenizer.enable_padding()

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        self._tokenizer = tokenizer
        self._session = session
        self._input_names = {inp.name for inp in session.get_inputs()}

    def _encode(self, texts: List[str]) -> List[List[float]]:
        self._load()
        if not texts:
            return []
        encs = self._tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)

        feed = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.array([e.type_ids for e in encs], dtype=np.int64)

        token_embeddings = self._session.run(None, feed)[0]
        mask = attention_mask[..., None].astype(np.float32)
        pooled = (token_embeddings * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.clip(norms, 1e-12, None)
        return normalized.tolist()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> List[float]:
        return self._encode([text])[0]


# Extract Data From the PDF File (lazy imports so web app stays fast)
def load_pdf_file(data):
    from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

    loader = DirectoryLoader(
        data,
        glob="*.pdf",
        loader_cls=PyPDFLoader,
    )
    return loader.load()


def filter_to_minimal_docs(docs):
    """
    Given a list of Document objects, return a new list of Document objects
    containing only 'source' in metadata and the original page_content.
    """
    from langchain_core.documents import Document

    minimal_docs = []
    for doc in docs:
        src = doc.metadata.get("source")
        minimal_docs.append(
            Document(
                page_content=doc.page_content,
                metadata={"source": src},
            )
        )
    return minimal_docs


# Split the Data into Text Chunks
def text_split(extracted_data):
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
    return text_splitter.split_documents(extracted_data)


# Load lightweight 384-d embeddings compatible with sentence-transformers/all-MiniLM-L6-v2
def download_hugging_face_embeddings():
    return MiniLMOnnxEmbeddings()
