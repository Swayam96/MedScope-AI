import os
from typing import List

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tokenizers import Tokenizer


class MiniLMOnnxEmbeddings(Embeddings):
    """Lightweight CPU-only ONNX embedder compatible with all-MiniLM-L6-v2 (384 dims)."""

    def __init__(
        self,
        repo_id: str = "sentence-transformers/all-MiniLM-L6-v2",
        model_file: str = "onnx/model_quint8_avx2.onnx",
        max_length: int = 256,
    ):
        self.repo_id = repo_id
        self.model_file = model_file
        self.max_length = max_length
        self._tokenizer = None
        self._session = None
        self._input_names = set()

    def _load(self):
        if self._session is not None:
            return
        tok_path = hf_hub_download(self.repo_id, "tokenizer.json")
        try:
            model_path = hf_hub_download(self.repo_id, self.model_file)
        except Exception:
            model_path = hf_hub_download(self.repo_id, "onnx/model.onnx")

        tokenizer = Tokenizer.from_file(tok_path)
        tokenizer.enable_truncation(max_length=self.max_length)
        tokenizer.enable_padding()

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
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


# Extract Data From the PDF File
def load_pdf_file(data):
    loader = DirectoryLoader(
        data,
        glob="*.pdf",
        loader_cls=PyPDFLoader,
    )
    return loader.load()


def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """
    Given a list of Document objects, return a new list of Document objects
    containing only 'source' in metadata and the original page_content.
    """
    minimal_docs: List[Document] = []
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
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
    return text_splitter.split_documents(extracted_data)


# Load lightweight 384-d embeddings compatible with sentence-transformers/all-MiniLM-L6-v2
def download_hugging_face_embeddings():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return MiniLMOnnxEmbeddings()
