from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


@dataclass(frozen=True)
class Recommendation:
    condition: str
    title: str
    summary: str
    rationale: str
    focus_foods: list[str] = field(default_factory=list)
    limit_foods: list[str] = field(default_factory=list)
    personalized_notes: list[str] = field(default_factory=list)
    disclaimer: str = (
        "Prototype recommendation for product evaluation only. Not a medical prescription."
    )


def _diet_specific_note(diet_type: str, bmi: float) -> list[str]:
    notes: list[str] = []

    if diet_type == "Vegetarian":
        notes.append("Use legumes, soy, yogurt, nuts, and seeds to improve fiber quality.")
    elif diet_type == "High Protein":
        notes.append("Increase plant diversity to balance a protein-heavy eating pattern.")
    elif diet_type == "High Carb":
        notes.append("Shift from refined carbohydrates toward legumes, vegetables, and intact grains.")
    elif diet_type == "Western":
        notes.append("Reduce ultra-processed foods and expand minimally processed plant foods.")

    if bmi >= 30:
        notes.append("Prioritize satiety, meal structure, and glycemic stability to support metabolic improvement.")
    elif bmi < 18.5:
        notes.append("Preserve calorie adequacy while improving nutrient density and gut-supportive foods.")

    return notes


def build_recommendation(
    condition: str,
    patient: Mapping[str, float | str],
    risk_profile: object | None = None,
) -> Recommendation:
    diet_type = str(patient["diet_type"])
    bmi = float(patient["bmi"])
    personalized_notes = _diet_specific_note(diet_type, bmi)

    if condition == "Inflammation Risk":
        return Recommendation(
            condition=condition,
            title="High-fiber anti-inflammatory plan",
            summary="Increase fermentable fiber and prebiotic intake to support anti-inflammatory gut function.",
            rationale="Lower faecalibacterium and butyrate patterns often align with an inflammatory risk signature.",
            focus_foods=[
                "oats and barley",
                "lentils and beans",
                "onion, garlic, leek",
                "berries and colorful vegetables",
                "nuts and seeds",
            ],
            limit_foods=[
                "ultra-processed snacks",
                "sugar-heavy beverages",
                "frequent low-fiber convenience meals",
            ],
            personalized_notes=personalized_notes,
        )

    if condition == "Metabolic Syndrome":
        return Recommendation(
            condition=condition,
            title="Lower-carb metabolic support plan",
            summary="Reduce refined carbohydrate load while improving fiber, polyphenols, and foods associated with Akkermansia support.",
            rationale="Higher BMI with lower Akkermansia tends to align with metabolic risk patterns in this MVP.",
            focus_foods=[
                "non-starchy vegetables",
                "legumes in controlled portions",
                "olive oil, nuts, seeds",
                "berries, pomegranate, cranberry",
                "plain yogurt or fermented foods if tolerated",
            ],
            limit_foods=[
                "refined grains",
                "sweets and desserts",
                "sugary drinks",
            ],
            personalized_notes=personalized_notes,
        )

    if condition == "Gut Dysbiosis":
        return Recommendation(
            condition=condition,
            title="Microbiome diversity restoration plan",
            summary="Increase plant diversity and add fermented foods gradually to support broader microbiome resilience.",
            rationale="A dysbiosis pattern in this MVP is tied to weaker short-chain-fatty-acid support and lower microbiome balance.",
            focus_foods=[
                "30-plant diversity target across the week",
                "beans, lentils, chickpeas",
                "fermented foods if tolerated",
                "whole grains",
                "polyphenol-rich fruits and vegetables",
            ],
            limit_foods=[
                "repetitive low-diversity meals",
                "highly processed foods",
            ],
            personalized_notes=personalized_notes,
        )

    return Recommendation(
        condition="Healthy",
        title="Maintenance and prevention plan",
        summary="Maintain diet quality, microbiome-supportive diversity, and stable fiber intake.",
        rationale="The current biomarker pattern is most consistent with the healthy reference class in this MVP.",
        focus_foods=[
            "consistent fiber intake",
            "plant diversity across the week",
            "fermented foods if already well tolerated",
            "regular meal quality",
        ],
        limit_foods=[
            "long stretches of highly processed eating",
        ],
        personalized_notes=personalized_notes,
    )

