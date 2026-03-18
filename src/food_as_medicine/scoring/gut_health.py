from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping


def _clamp(value: float, lower: float = 0.0, upper: float = 100.0) -> float:
    return max(lower, min(upper, value))


def _to_percentage(value: float) -> float:
    return _clamp(round(value, 2))


def _risk_label(score: float) -> str:
    if score < 33:
        return "Low"
    if score < 66:
        return "Moderate"
    return "High"


def _bacteria_norm(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _metabolite_norm(value: float) -> float:
    return max(0.0, min(1.0, float(value) / 10.0))


def _bmi_risk(bmi: float) -> float:
    bmi_value = float(bmi)
    if bmi_value <= 24.9:
        return 0.0
    return max(0.0, min(1.0, (bmi_value - 24.9) / 15.0))


def _bacteroides_balance(value: float) -> float:
    normalized = _bacteria_norm(value)
    return max(0.0, 1.0 - abs(normalized - 0.5) * 2.0)


@dataclass(frozen=True)
class RiskIndicator:
    score: float
    label: str


@dataclass(frozen=True)
class RiskProfile:
    gut_health_score: float
    inflammation_risk: RiskIndicator
    dysbiosis_risk: RiskIndicator
    metabolic_risk: RiskIndicator
    contributors: Dict[str, float]


def build_risk_profile(
    patient: Mapping[str, float | str],
    probabilities: Mapping[str, float] | None = None,
) -> RiskProfile:
    probabilities = probabilities or {}

    faecalibacterium = _bacteria_norm(float(patient["faecalibacterium"]))
    akkermansia = _bacteria_norm(float(patient["akkermansia"]))
    bacteroides_balance = _bacteroides_balance(float(patient["bacteroides"]))
    butyrate = _metabolite_norm(float(patient["butyrate"]))
    acetate = _metabolite_norm(float(patient["acetate"]))
    propionate = _metabolite_norm(float(patient["propionate"]))
    bmi_risk = _bmi_risk(float(patient["bmi"]))

    inflammation_probability = float(probabilities.get("Inflammation Risk", 0.0))
    dysbiosis_probability = float(probabilities.get("Gut Dysbiosis", 0.0))
    metabolic_probability = float(probabilities.get("Metabolic Syndrome", 0.0))
    healthy_probability = float(probabilities.get("Healthy", 0.0))

    inflammation_risk = _to_percentage(
        (
            (1.0 - faecalibacterium) * 0.45
            + (1.0 - butyrate) * 0.35
            + inflammation_probability * 0.20
        )
        * 100.0
    )
    dysbiosis_risk = _to_percentage(
        (
            (1.0 - butyrate) * 0.25
            + (1.0 - faecalibacterium) * 0.20
            + (1.0 - bacteroides_balance) * 0.20
            + dysbiosis_probability * 0.35
        )
        * 100.0
    )
    metabolic_risk = _to_percentage(
        (
            bmi_risk * 0.45
            + (1.0 - akkermansia) * 0.30
            + metabolic_probability * 0.25
        )
        * 100.0
    )

    biomarker_strength = (
        faecalibacterium * 0.25
        + akkermansia * 0.20
        + bacteroides_balance * 0.10
        + butyrate * 0.20
        + acetate * 0.10
        + propionate * 0.10
        + healthy_probability * 0.05
    )
    penalty = (
        inflammation_risk / 100.0 * 0.25
        + dysbiosis_risk / 100.0 * 0.20
        + metabolic_risk / 100.0 * 0.25
        + bmi_risk * 0.10
    )
    gut_health_score = _to_percentage((biomarker_strength - penalty + 0.35) * 100.0)

    return RiskProfile(
        gut_health_score=gut_health_score,
        inflammation_risk=RiskIndicator(
            score=inflammation_risk,
            label=_risk_label(inflammation_risk),
        ),
        dysbiosis_risk=RiskIndicator(
            score=dysbiosis_risk,
            label=_risk_label(dysbiosis_risk),
        ),
        metabolic_risk=RiskIndicator(
            score=metabolic_risk,
            label=_risk_label(metabolic_risk),
        ),
        contributors={
            "faecalibacterium": round(faecalibacterium, 4),
            "akkermansia": round(akkermansia, 4),
            "bacteroides_balance": round(bacteroides_balance, 4),
            "butyrate": round(butyrate, 4),
            "acetate": round(acetate, 4),
            "propionate": round(propionate, 4),
            "bmi_risk": round(bmi_risk, 4),
        },
    )

