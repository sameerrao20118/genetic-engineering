from __future__ import annotations

from food_as_medicine.recommendations.rules import build_recommendation


def test_recommendations_cover_each_condition() -> None:
    patient = {
        "age": 40,
        "bmi": 31.0,
        "diet_type": "High Carb",
        "faecalibacterium": 0.2,
        "akkermansia": 0.1,
        "bacteroides": 0.6,
        "butyrate": 1.5,
        "acetate": 6.2,
        "propionate": 6.4,
    }

    titles = {
        condition: build_recommendation(condition, patient).title
        for condition in [
            "Healthy",
            "Inflammation Risk",
            "Gut Dysbiosis",
            "Metabolic Syndrome",
        ]
    }

    assert "Maintenance" in titles["Healthy"]
    assert "anti-inflammatory" in titles["Inflammation Risk"].lower()
    assert "diversity" in titles["Gut Dysbiosis"].lower()
    assert "metabolic" in titles["Metabolic Syndrome"].lower()

