from __future__ import annotations

from food_as_medicine.scoring.gut_health import build_risk_profile


def test_risk_profile_rewards_healthier_pattern() -> None:
    healthier = {
        "age": 32,
        "bmi": 22.5,
        "diet_type": "Balanced",
        "faecalibacterium": 0.85,
        "akkermansia": 0.78,
        "bacteroides": 0.48,
        "butyrate": 8.1,
        "acetate": 5.0,
        "propionate": 5.1,
    }
    riskier = {
        "age": 55,
        "bmi": 34.0,
        "diet_type": "Western",
        "faecalibacterium": 0.15,
        "akkermansia": 0.08,
        "bacteroides": 0.90,
        "butyrate": 1.2,
        "acetate": 6.0,
        "propionate": 6.6,
    }

    healthy_profile = build_risk_profile(healthier, {"Healthy": 0.8})
    risky_profile = build_risk_profile(riskier, {"Metabolic Syndrome": 0.7})

    assert healthy_profile.gut_health_score > risky_profile.gut_health_score
    assert healthy_profile.inflammation_risk.score < risky_profile.inflammation_risk.score
    assert healthy_profile.metabolic_risk.score < risky_profile.metabolic_risk.score

