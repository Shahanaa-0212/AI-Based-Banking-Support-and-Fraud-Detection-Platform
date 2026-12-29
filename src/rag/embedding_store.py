
import faiss
import numpy as np

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def create_document_chunks(policy_documents, policy_files):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []

    for category, content in policy_documents.items():
        chunks = text_splitter.split_text(content)

        for index, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"{category}_{index + 1}",
                "category": category,
                "source": policy_files[category],
                "text": chunk
            })

    return all_chunks


def create_embedding_store(all_chunks):
    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    chunk_texts = [
        chunk["text"] for chunk in all_chunks
    ]

    chunk_embeddings = embedding_model.encode(
        chunk_texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embedding_matrix = np.asarray(
        chunk_embeddings,
        dtype=np.float32
    )

    faiss.normalize_L2(embedding_matrix)

    embedding_dimension = embedding_matrix.shape[1]

    faiss_index = faiss.IndexFlatIP(embedding_dimension)
    faiss_index.add(embedding_matrix)

    return embedding_model, embedding_matrix, faiss_index
