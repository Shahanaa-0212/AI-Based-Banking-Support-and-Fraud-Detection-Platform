
from unittest.mock import MagicMock, patch

from src.response_generation.response_pipeline import (
    BankingSupportSystem
)


@patch(
    "src.response_generation.response_pipeline.generate_response"
)
@patch(
    "src.response_generation.response_pipeline.BankingRAGPipeline"
)
def test_customer_query_pipeline(mock_rag, mock_generate):

    mock_rag_instance = MagicMock()
    mock_rag.return_value = mock_rag_instance

    mock_documents = [
        {
            "chunk_id": "fraud_3",
            "category": "fraud",
            "source": "fraud_handling_policy.txt",
            "text": "Customers must report unauthorized transactions.",
            "similarity_score": 0.85
        }
    ]

    mock_rag_instance.process_query.return_value = {
        "query": "I noticed an unauthorized transaction.",
        "predicted_intent": "Fraud/Unauthorized",
        "rag_category": "fraud",
        "retrieved_documents": mock_documents
    }

    mock_generate.return_value = "Please report the transaction."

    banking_system = BankingSupportSystem()

    result = banking_system.process_customer_query(
        "I noticed an unauthorized transaction."
    )

    assert result["predicted_intent"] == "Fraud/Unauthorized"
    assert result["rag_category"] == "fraud"
    assert result["retrieved_documents"] == mock_documents
    assert result["response"] == "Please report the transaction."

    mock_rag_instance.process_query.assert_called_once()
    mock_generate.assert_called_once()


@patch(
    "src.response_generation.response_pipeline.generate_response"
)
@patch(
    "src.response_generation.response_pipeline.BankingRAGPipeline"
)
def test_account_access_fallback(mock_rag, mock_generate):

    mock_rag_instance = MagicMock()
    mock_rag.return_value = mock_rag_instance

    mock_rag_instance.process_query.return_value = {
        "query": "I cannot log in.",
        "predicted_intent": "Account Access",
        "rag_category": None,
        "retrieved_documents": []
    }

    mock_generate.return_value = (
        "I could not find relevant information."
    )

    banking_system = BankingSupportSystem()

    result = banking_system.process_customer_query(
        "I cannot log in."
    )

    assert result["predicted_intent"] == "Account Access"
    assert result["rag_category"] is None
    assert result["retrieved_documents"] == []

    mock_generate.assert_called_once_with(
        query="I cannot log in.",
        retrieved_documents=[]
    )
