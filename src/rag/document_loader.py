
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_DIR / "data" / "raw"

POLICY_FILES = {
    "fraud": "fraud_handling_policy.txt",
    "kyc": "kyc_policy.txt",
    "loan": "loan_processing_policy.txt",
    "refund_dispute": "refund_dispute_policy.txt"
}


def load_policy_documents():
    policy_documents = {}

    for category, filename in POLICY_FILES.items():
        file_path = RAW_DATA_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(
                f"Policy document not found: {file_path}"
            )

        content = file_path.read_text(encoding="utf-8")

        if not content.strip():
            raise ValueError(
                f"Policy document is empty: {filename}"
            )

        policy_documents[category] = content

    return policy_documents
