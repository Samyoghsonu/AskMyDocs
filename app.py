"""Command-line example for the document RAG pipeline.

This file demonstrates the main stages of the project without the Streamlit
interface. The executable example at the bottom loads an existing FAISS index,
retrieves relevant document chunks, and sends those chunks to Groq to generate
an answer.

The commented walkthrough can also be used when building a new index from the
files inside the local ``data`` directory.
"""

from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.embedding import EmbeddingPipeline
from src.search import RAGSearch


if __name__ == "__main__":
    # ---------------------------------------------------------------------
    # COMPLETE PIPELINE WALKTHROUGH
    # ---------------------------------------------------------------------

    # STEP 1: LOAD, CHUNK, AND EMBED THE SOURCE DOCUMENTS
    #
    # ``load_all_documents`` scans the data directory and converts each
    # supported file into one or more LangChain Document objects. The
    # EmbeddingPipeline then divides long documents into overlapping chunks
    # and converts every chunk into a numeric embedding vector.
    #
    # docs = load_all_documents("data")
    # print(f"Loaded {len(docs)} documents.")
    # embedding_pipeline = EmbeddingPipeline()
    # chunks = embedding_pipeline.chunk_documents(docs)
    # chunk_vectors = embedding_pipeline.embed_chunks(chunks)
    # print(chunk_vectors)

    # STEP 2: BUILD AND SAVE THE FAISS VECTOR INDEX
    #
    # This step runs chunking and embedding internally, adds the vectors to a
    # FAISS index, and saves both the index and chunk metadata in faiss_store/.
    # Run it whenever the contents of the data directory change.
    #
    # docs = load_all_documents("data")
    # store = FaissVectorStore("faiss_store")
    # store.build_from_documents(docs)

    # STEP 3: LOAD AN EXISTING VECTOR INDEX
    #
    # Loading avoids rebuilding embeddings every time the application starts.
    # The saved faiss.index and metadata.pkl files must already exist.
    #
    # store = FaissVectorStore("faiss_store")
    # store.load()

    # STEP 4: RETRIEVE DOCUMENT CHUNKS WITHOUT CALLING THE LLM
    #
    # ``query`` embeds the question and returns the closest chunks together
    # with their FAISS distances and source metadata.
    #
    # results = store.query("What is attention mechanism?", top_k=3)
    # print(results)

    # STEP 5: RETRIEVE CONTEXT AND GENERATE A GROQ ANSWER
    #
    # RAGSearch performs similarity search, joins the retrieved chunk text into
    # a context prompt, invokes the configured Groq model, and returns its text.
    #
    # rag_search = RAGSearch()
    # query = "Which Census reports discuss economic well-being?"
    # summary = rag_search.search_and_summarize(query, top_k=3)
    # print("Summary:", summary)

    # ---------------------------------------------------------------------
    # ACTIVE EXAMPLE
    # ---------------------------------------------------------------------

    # Create a vector-store object that points to the previously saved index.
    store = FaissVectorStore("faiss_store")

    # Read faiss.index and metadata.pkl from disk into memory.
    # To rebuild the index, run STEP 2 above before loading it.
    # store.build_from_documents(docs)
    store.load()

    # Initialize the retrieval-and-generation helper. It loads the same saved
    # vector index and prepares the configured Groq chat model.
    rag_search = RAGSearch()

    # Retrieve the three most relevant chunks and ask Groq to summarize them
    # specifically for this question.
    query = "provide me the education details of samyogh chilivery"
    summary = rag_search.search_and_summarize(query, top_k=3)

    # Print the final generated answer in the terminal.
    print("Summary:", summary)

    # Use this form when only raw FAISS retrieval results are needed:
    # print(store.query(query, top_k=3))
