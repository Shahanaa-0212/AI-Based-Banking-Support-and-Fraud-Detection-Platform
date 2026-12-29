
from unittest.mock import MagicMock, patch

from src.response_generation.groq_client import generate_response


def test_empty_documents_returns_fallback():
    result = generate_response(
        "How can I access my bank account?",
        []
    )

    assert "could not find relevant information" in result.lower()
    assert "verified official support channels" in result.lower()


@patch("src.response_generation.groq_client.Groq")
def test_generated_response_contains_sources_and_disclaimer(mock_groq):
    mock_client = MagicMock()
    mock_groq.return_value = mock_client

    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[
            MagicMock(
                message=MagicMock(
                    content="Report the transaction within 72 hours."
                ),
                finish_reason="stop"
            )
        ]
    )

    documents = [
        {
            "chunk_id": "fraud_3",
            "source": "fraud_handling_policy.txt",
            "text": "Customers must report within 72 hours."
        }
    ]

    result = generate_response(
        "How do I report fraud?",
        documents
    )

    assert "Report the transaction within 72 hours." in result
    assert "fraud_3" in result
    assert "fraud_handling_policy.txt" in result
    assert result.count("Note: This response is based on synthetic policy") == 1


@patch("src.response_generation.groq_client.Groq")
def test_incomplete_response_has_warning(mock_groq):
    mock_client = MagicMock()
    mock_groq.return_value = mock_client

    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[
            MagicMock(
                message=MagicMock(content="The policy states..."),
                finish_reason="length"
            )
        ]
    )

    documents = [
        {
            "chunk_id": "loan_4",
            "source": "loan_processing_policy.txt",
            "text": "Standard personal loan processing takes 3-5 working days."
        }
    ]

    result = generate_response(
        "How long does a personal loan take?",
        documents
    )

    assert "response may be incomplete" in result.lower()
