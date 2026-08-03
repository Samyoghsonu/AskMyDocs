"""Split LangChain documents into chunks and create semantic embeddings.

Embeddings are numeric representations of text. Texts with similar meanings
produce vectors that are close to each other, which allows FAISS to retrieve
document passages related to a user's question.
"""

from typing import List, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
from src.data_loader import load_all_documents

class EmbeddingPipeline:
    """Prepare document chunks and encode them with Sentence Transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", chunk_size: int = 1000, chunk_overlap: int = 200):
        """Initialize the chunking settings and load the embedding model.

        ``chunk_overlap`` repeats a small amount of text between neighboring
        chunks so that useful context is not lost at a chunk boundary.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model = SentenceTransformer(model_name)
        print(f"[INFO] Loaded embedding model: {model_name}")

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        """Split documents while preserving their original metadata.

        Separators are attempted from strongest to weakest: paragraph, line,
        word, and finally character boundaries. This favors readable chunks
        while still guaranteeing that very long text can be divided.
        """
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        chunks = splitter.split_documents(documents)
        print(f"[INFO] Split {len(documents)} documents into {len(chunks)} chunks.")
        return chunks

    def embed_chunks(self, chunks: List[Any]) -> np.ndarray:
        """Convert chunk text into a two-dimensional NumPy embedding array.

        Each row corresponds to one chunk, and each column is one dimension of
        the embedding model's vector representation.
        """
        # Only page_content is embedded. File names, page numbers, and other
        # metadata remain attached separately for citations and display.
        texts = [chunk.page_content for chunk in chunks]
        print(f"[INFO] Generating embeddings for {len(texts)} chunks...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"[INFO] Embeddings shape: {embeddings.shape}")
        return embeddings

# Running this module directly demonstrates the complete embedding stage.
if __name__ == "__main__":
    # Load source files, split them, and encode every resulting chunk.
    docs = load_all_documents("data")
    emb_pipe = EmbeddingPipeline()
    chunks = emb_pipe.chunk_documents(docs)
    embeddings = emb_pipe.embed_chunks(chunks)
    print("[INFO] Example embedding:", embeddings[0] if len(embeddings) > 0 else None)
