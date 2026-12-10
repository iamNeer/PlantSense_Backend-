from .rose_remedy_knowledge import ROSE_REMEDIES


def infer_severity(confidence):
    if confidence >= 0.85:
        return "severe"
    elif confidence >= 0.60:
        return "moderate"
    else:
        return "mild"

def best_remedy(disease, confidence):
    # Healthy leaf
    if disease == "Healthy":
        return {
            "treatment": ROSE_REMEDIES["Healthy"]["treatment"],
            "prevention": ROSE_REMEDIES["Healthy"]["care"]
        }

    # Disease not found / uncertain
    if "consult expert" in disease.lower():
        return {"treatment": ["Consult agricultural expert"], "prevention": []}

    severity = infer_severity(confidence)
    disease_data = ROSE_REMEDIES.get(disease)

    if not disease_data:
        return {"treatment": ["Consult agricultural expert"], "prevention": []}

    remedy = disease_data.get(severity) or disease_data.get("moderate") or disease_data.get("mild")
    if remedy is None:
        remedy = {"treatment": ["Consult expert"], "prevention": []}

    # Optional: prioritize non-chemical treatments first for mild/moderate
    if severity in ["mild", "moderate"]:
        remedy["treatment"] = sorted(remedy["treatment"], key=lambda x: "spray" in x.lower())

    return remedy
