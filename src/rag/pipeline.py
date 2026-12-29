
import joblib
from pathlib import Path

from src.rag.document_loader import (
    load_policy_documents,
    POLICY_FILES
)
from src.rag.embedding_store import (
    create_document_chunks,
    create_embedding_store
)
from src.rag.retriever import retrieve_documents_by_category


PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_DIR / "models"

INTENT_TO_POLICY = {
    "Fraud/Unauthorized": "fraud",
    "KYC": "kyc",
    "Loan": "loan",
    "Account Access": None
}


class BankingRAGPipeline:

    def __init__(self):
        self.intent_classifier = joblib.load(
            MODEL_DIR / "intent_classifier.pkl"
        )

        self.tfidf_vectorizer = joblib.load(
            MODEL_DIR / "tfidf_vectorizer.pkl"
        )

        self.category_encoder = joblib.load(
            MODEL_DIR / "category_encoder.pkl"
        )

        self.policy_documents = load_policy_documents()

        self.all_chunks = create_document_chunks(
            self.policy_documents,
            POLICY_FILES
        )

        (
            self.embedding_model,
            self.embedding_matrix,
            self.faiss_index
        ) = create_embedding_store(self.all_chunks)

    def process_query(self, query, top_k=3):

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        encoded_prediction = self.intent_classifier.predict(
            self.tfidf_vectorizer.transform([query.lower()])
        )[0]

        predicted_category = self.category_encoder.inverse_transform(
            [encoded_prediction]
        )[0]

        rag_category = INTENT_TO_POLICY[predicted_category]

        if rag_category is None:
            retrieved_documents = []
        else:
            retrieved_documents = retrieve_documents_by_category(
                query=query,
                category=rag_category,
                all_chunks=self.all_chunks,
                embedding_model=self.embedding_model,
                embedding_matrix=self.embedding_matrix,
                top_k=top_k
            )

        return {
            "query": query,
            "predicted_intent": predicted_category,
            "rag_category": rag_category,
            "retrieved_documents": retrieved_documents
        }
