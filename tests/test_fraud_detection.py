from src.fraud_detection.predict import predict_fraud


def test_prediction_output_structure():
    transaction = {
        "amount_inr": 25000,
        "hour_of_day": 22,
        "month": 10,
        "day": 25,
        "day_of_week_num": 2,
        "is_weekend": 0
    }

    result = predict_fraud(transaction)

    assert "fraud_prediction" in result
    assert "fraud_probability" in result
    assert "risk_status" in result


def test_probability_range():
    transaction = {
        "amount_inr": 25000,
        "hour_of_day": 22,
        "month": 10,
        "day": 25,
        "day_of_week_num": 2,
        "is_weekend": 0
    }

    result = predict_fraud(transaction)

    assert 0 <= result["fraud_probability"] <= 1


def test_risk_status_matches_prediction():
    transaction = {
        "amount_inr": 25000,
        "hour_of_day": 22,
        "month": 10,
        "day": 25,
        "day_of_week_num": 2,
        "is_weekend": 0
    }

    result = predict_fraud(transaction)

    if result["fraud_prediction"] == 1:
        assert result["risk_status"] == "High Risk"
    else:
        assert result["risk_status"] == "Low Risk"