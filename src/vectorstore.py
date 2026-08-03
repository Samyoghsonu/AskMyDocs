"""Create, persist, and query a FAISS vector index.

FAISS stores document embeddings and finds the vectors nearest to a question
embedding. A separate metadata file maintains the relationship between each
vector and its original chunk text, source file, and page information.
"""

import os
import faiss
import numpy as np
import pickle
from typing import List, Any
from sentence_transformers import SentenceTransformer
from src.embedding import EmbeddingPipeline

class FaissVectorStore:
    """Manage a local FAISS index and its associated chunk metadata."""

    def __init__(self, persist_dir: str = "faiss_store", embedding_model: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        """Configure persistence, embedding, and chunking settings.

        The index starts empty until ``build_from_documents`` or ``load`` is
        called. The persistence directory is created if it does not exist.
        """
        self.persist_dir = persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)
        self.index = None
        self.metadata = []
        self.embedding_model = embedding_model
        self.model = SentenceTransformer(embedding_model)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        print(f"[INFO] Loaded embedding model: {embedding_model}")

    def build_from_documents(self, documents: List[Any]):
        """Chunk documents, embed them, build an index, and save it to disk."""
        print(f"[INFO] Building vector store from {len(documents)} raw documents...")

        # Use the shared embedding pipeline so indexing and standalone
        # embedding experiments follow the same chunking behavior.
        emb_pipe = EmbeddingPipeline(model_name=self.embedding_model, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
        chunks = emb_pipe.chunk_documents(documents)
        embeddings = emb_pipe.embed_chunks(chunks)

        # Preserve loader metadata (source filename, PDF page number, etc.) so
        # callers can display meaningful citations alongside retrieved text.
        metadatas = [
            {**getattr(chunk, "metadata", {}), "text": chunk.page_content}
            for chunk in chunks
        ]
        # FAISS expects float32 vectors. Add vectors and metadata in identical
        # order so each search result can be mapped back to its source chunk.
        self.add_embeddings(np.array(embeddings).astype('float32'), metadatas)

        # Persist the completed index so future processes can load it quickly.
        self.save()
        print(f"[INFO] Vector store built and saved to {self.persist_dir}")

    def add_embeddings(self, embeddings: np.ndarray, metadatas: List[Any] = None):
        """Add precomputed embeddings and matching metadata to the index."""
        # The number of vector columns determines the FAISS index dimension.
        dim = embeddings.shape[1]
        if self.index is None:
            # IndexFlatL2 performs exact nearest-neighbor search using squared
            # Euclidean distance. A lower distance means a closer match.
            self.index = faiss.IndexFlatL2(dim)

        # Metadata is extended in the same order as vectors are appended.
        self.index.add(embeddings)
        if metadatas:
            self.metadata.extend(metadatas)
        print(f"[INFO] Added {embeddings.shape[0]} vectors to Faiss index.")

    def save(self):
        """Persist the FAISS index and chunk metadata as two matching files."""
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")

        # FAISS uses its native binary format, while pickle retains Python
        # dictionaries containing source metadata and original chunk text.
        faiss.write_index(self.index, faiss_path)
        with open(meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"[INFO] Saved Faiss index and metadata to {self.persist_dir}")

    def load(self):
        """Restore a previously saved index and its metadata from disk."""
        faiss_path = os.path.join(self.persist_dir, "faiss.index")
        meta_path = os.path.join(self.persist_dir, "metadata.pkl")

        # Both files must come from the same build so vector positions continue
        # to align with their corresponding metadata entries.
        self.index = faiss.read_index(faiss_path)
        with open(meta_path, "rb") as f:
            self.metadata = pickle.load(f)
        print(f"[INFO] Loaded Faiss index and metadata from {self.persist_dir}")

    def search(self, query_embedding: np.ndarray, top_k: int = 5):
        """Return the nearest indexed chunks for an already embedded query."""
        # An empty or uninitialized store has nothing to retrieve.
        if self.index is None or self.index.ntotal == 0:
            return []

        # FAISS pads results with an index of -1 when k is larger than the
        # index. Clamping prevents that value from selecting the last chunk.
        safe_top_k = min(top_k, self.index.ntotal)

        # D contains distances and I contains their matching vector positions.
        D, I = self.index.search(query_embedding, safe_top_k)
        results = []
        for idx, dist in zip(I[0], D[0]):
            if idx < 0:
                continue
            meta = self.metadata[idx] if idx < len(self.metadata) else None

            # Convert NumPy/FAISS scalar values to ordinary Python types so the
            # result is easier to print, serialize, and display in Streamlit.
            results.append(
                {"index": int(idx), "distance": float(dist), "metadata": meta}
            )
        return results

    def query(self, query_text: str, top_k: int = 5):
        """Embed a text question and return its nearest document chunks."""
        print(f"[INFO] Querying vector store for: '{query_text}'")

        # Use the same embedding model that created the indexed vectors. FAISS
        # expects a batch-shaped float32 array, even for a single question.
        query_emb = self.model.encode([query_text]).astype('float32')
        return self.search(query_emb, top_k=top_k)

# Running this module directly builds, reloads, and queries a sample index.
if __name__ == "__main__":
    from data_loader import load_all_documents
    docs = load_all_documents("data")
    store = FaissVectorStore("faiss_store")
    store.build_from_documents(docs)
    store.load()
    print(store.query("What is attention mechanism?", top_k=3))
