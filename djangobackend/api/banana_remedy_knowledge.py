# Knowledge base for banana diseases
# Keys must match your disease classes exactly
# ['black_sigatoka', 'healthy', 'insect_pest', 'moko', 'panama_disease']

BANANA_REMEDIES = {
    "healthy": {
        "severity": "None",
        "treatment": [
            "No treatment required",
            "Maintain regular watering and fertilization",
            "Monitor leaves weekly for early symptoms"
        ],
        "prevention": [
            "Ensure good air circulation",
            "Avoid waterlogging",
            "Maintain soil health"
        ]
    },
    "black_sigatoka": {
        "mild": {
            "treatment": [
                "Remove affected leaves",
                "Apply neem oil weekly",
                "Avoid splashing water on leaves"
            ],
            "prevention": [
                "Space plants properly",
                "Mulch soil to reduce spore spread",
                "Clean fallen leaves regularly"
            ]
        },
        "moderate": {
            "treatment": [
                "Prune infected areas",
                "Apply fungicide (chlorothalonil or mancozeb)",
                "Repeat fungicide every 7–10 days"
            ],
            "prevention": [
                "Improve air circulation",
                "Use disease-resistant banana varieties",
                "Monitor plants weekly"
            ]
        },
        "severe": {
            "treatment": [
                "Remove heavily infected leaves",
                "Apply systemic fungicide",
                "Isolate severely infected plants"
            ],
            "prevention": [
                "Strict sanitation",
                "Avoid replanting in infected soil",
                "Weekly inspection"
            ]
        }
    },
    "insect_pest": {
        "mild": {
            "treatment": ["Manual removal of pests", "Use neem oil spray"],
            "prevention": ["Monitor plants weekly", "Introduce beneficial insects"]
        },
        "moderate": {
            "treatment": ["Apply organic insecticide", "Prune affected areas"],
            "prevention": ["Improve ventilation", "Keep leaves dry"]
        },
        "severe": {
            "treatment": ["Use systemic insecticide", "Remove heavily affected plants"],
            "prevention": ["Maintain strict garden hygiene"]
        }
    },
    "moko": {
        "moderate": {
            "treatment": ["Remove affected plants", "Apply copper-based fungicide"],
            "prevention": ["Plant resistant varieties", "Avoid waterlogging"]
        }
    },
    "panama_disease": {
        "moderate": {
            "treatment": ["Remove infected plants", "Disinfect tools regularly"],
            "prevention": ["Avoid planting susceptible varieties in infected soil"]
        }
    }
}
