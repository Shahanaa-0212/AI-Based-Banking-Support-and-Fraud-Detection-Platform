
from src.rag.pipeline import BankingRAGPipeline
from src.response_generation.groq_client import generate_response


class BankingSupportSystem:

    def __init__(self):
        self.rag_pipeline = BankingRAGPipeline()

    def process_customer_query(self, query):

        retrieval_result = self.rag_pipeline.process_query(query)

        response = generate_response(
            query=query,
            retrieved_documents=retrieval_result[
                "retrieved_documents"
            ]
        )

        return {
            "query": query,
            "predicted_intent": retrieval_result[
                "predicted_intent"
            ],
            "rag_category": retrieval_result["rag_category"],
            "retrieved_documents": retrieval_result[
                "retrieved_documents"
            ],
            "response": response
        }
