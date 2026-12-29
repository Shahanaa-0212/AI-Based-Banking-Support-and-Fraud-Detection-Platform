
import faiss
import numpy as np


def retrieve_documents_by_category(
    query,
    category,
    all_chunks,
    embedding_model,
    embedding_matrix,
    top_k=3
):
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    category_indices = [
        index
        for index, chunk in enumerate(all_chunks)
        if chunk["category"] == category
    ]

    if not category_indices:
        return []

    category_embeddings = embedding_matrix[category_indices].copy()

    category_index = faiss.IndexFlatIP(
        category_embeddings.shape[1]
    )

    category_index.add(category_embeddings)

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True
    ).astype(np.float32)

    faiss.normalize_L2(query_embedding)

    scores, indices = category_index.search(
        query_embedding,
        min(top_k, len(category_indices))
    )

    results = []

    for score, local_index in zip(scores[0], indices[0]):
        if local_index == -1:
            continue

        original_index = category_indices[local_index]
        chunk = all_chunks[original_index]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "category": chunk["category"],
            "source": chunk["source"],
            "text": chunk["text"],
            "similarity_score": float(score)
        })

    return results
