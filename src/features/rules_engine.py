# src/features/rules_engine.py
def run_rules(tx, model_score):
    """
    tx: a pydantic TransactionIn object or pandas Series
    model_score: float probability from model
    returns: list of rule names triggered
    """
    rules = []

    # high amount rule
    try:
        amount = float(tx.amount)
        if amount > 1000:
            rules.append("high_amount")
    except Exception:
        pass

    # high risk country
    try:
        if tx.country and tx.country.upper() in {"NG", "PK", "RU"}:
            rules.append("high_risk_country")
    except Exception:
        pass

    # very high model score
    if model_score >= 0.9:
        rules.append("very_high_model_score")
    elif model_score >= 0.75:
        rules.append("high_model_score")

    return rules
