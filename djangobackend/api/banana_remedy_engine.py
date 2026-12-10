from .banana_remedy_knowledge import BANANA_REMEDIES

def infer_severity(confidence: float) -> str:
    """Infer disease severity from confidence score."""
    if confidence >= 0.85:
        return "severe"
    elif confidence >= 0.60:
        return "moderate"
    else:
        return "mild"

def best_remedy(disease: str, confidence: float) -> dict:
    """
    Returns treatment and prevention advice for a banana disease.
    
    Arguments:
        disease (str): Disease label predicted by model
        confidence (float): Confidence score of prediction
    
    Returns:
        dict: {"treatment": [...], "prevention": [...]}
    """
    disease_key = disease.lower()  # Normalize key

    # Healthy leaf
    if disease_key == "healthy":
        return {
            "treatment": BANANA_REMEDIES.get("healthy", {}).get("treatment", ["No treatment available"]),
            "prevention": BANANA_REMEDIES.get("healthy", {}).get("prevention", [])
        }

    # Disease not found / uncertain
    if "consult expert" in disease_key:
        return {"treatment": ["Consult agricultural expert"], "prevention": []}

    severity = infer_severity(confidence)
    disease_data = BANANA_REMEDIES.get(disease_key)

    if not disease_data:
        return {"treatment": ["Consult agricultural expert"], "prevention": []}

    remedy = disease_data.get(severity) or disease_data.get("moderate") or disease_data.get("mild")
    if remedy is None:
        remedy = {"treatment": ["Consult expert"], "prevention": []}

    # Optional: prioritize non-chemical treatments first for mild/moderate
    if severity in ["mild", "moderate"]:
        remedy["treatment"] = sorted(remedy["treatment"], key=lambda x: "spray" in x.lower())

    return remedy
