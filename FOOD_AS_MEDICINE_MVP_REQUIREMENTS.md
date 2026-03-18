# Food as Medicine MVP Requirements

## 1. Purpose

This document captures the current MVP requirements for the Food as Medicine platform in a structured format, without losing context from the working notes, dataset, PDF concept note, and presentation deck.

The goal is to preserve:

- what data is available today
- what the first model should do
- how recommendations should be generated
- what the dashboard should show
- how the MVP should be positioned strategically
- how this architecture should evolve when real clinical data becomes available

## 2. Source Inputs

The requirements in this document were consolidated from the following artifacts:

- Dataset: `/Users/sameera/Downloads/food_medicine_mvp_dataset.csv`
- Concept note: `/Users/sameera/Downloads/food as medicine Intro.pdf`
- Presentation deck: `/Users/sameera/Downloads/FoodIsMedicine_Presentation.pptx`
- User-provided product notes in this thread

### 2.1 Canonical Working Data Format

For the current MVP, the data has already been converted into a `.csv` file so the future codebase can directly load, process, and use it for model training and prediction workflows.

This means:

- the CSV file is the canonical machine-readable input for the first implementation
- the PDF and PPTX are reference documents for business, scientific, and product context
- the model pipeline should be built to read from the CSV structure first
- once the code is built, this CSV should be the primary dataset used to run the model
- future real clinical or lab data should be transformed into the same or compatible tabular structure wherever possible

## 3. Product Vision

Build an AI-driven Food as Medicine platform that integrates biomarker data, microbiome insights, diet/lifestyle inputs, and personalized nutritional interventions to support prevention and management of chronic conditions linked to inflammation, gut dysbiosis, and metabolic risk.

The MVP is intended to prove the end-to-end workflow:

1. ingest structured patient and biomarker data
2. generate a health risk classification
3. map the classification to a food-based intervention
4. present the result in a clear dashboard
5. preserve the architecture so it can later use real lab and clinical data

## 4. Current Dataset Overview

### 4.1 File Summary

The current MVP dataset is a structured CSV with:

- 1,000 patient records
- 11 columns total
- no missing values detected
- a model-friendly tabular structure that can be directly used once the code pipeline is implemented

### 4.2 Dataset Schema

| Column | Type | Description | Role |
|---|---|---|---|
| `patient_id` | integer | Unique patient identifier | Identifier only, not for modeling |
| `age` | numeric | Patient age | Input feature |
| `bmi` | numeric | Body mass index | Input feature |
| `diet_type` | categorical | Reported diet pattern | Input feature |
| `faecalibacterium` | numeric | Anti-inflammatory microbiome marker | Input feature |
| `akkermansia` | numeric | Metabolic health marker | Input feature |
| `bacteroides` | numeric | Diet-linked microbiome marker | Input feature |
| `butyrate` | numeric | Gut health metabolite marker | Input feature |
| `acetate` | numeric | Metabolite marker | Input feature |
| `propionate` | numeric | Metabolite marker | Input feature |
| `condition` | categorical | Health condition label | Modeling target |

### 4.3 Fields Included in the Dataset

#### Patient Profile

- `age`
- `bmi`
- `diet_type`

#### Microbiome Markers

- `faecalibacterium`
  - interpreted as an anti-inflammatory marker
- `akkermansia`
  - interpreted as a metabolic health marker
- `bacteroides`
  - interpreted as a diet-linked marker

#### Metabolite Markers

- `butyrate`
  - interpreted as a gut health marker
- `acetate`
- `propionate`

#### Output Label for Modeling

- `condition`
  - `Healthy`
  - `Inflammation Risk`
  - `Gut Dysbiosis`
  - `Metabolic Syndrome`

### 4.4 Dataset Distributions

#### Condition Distribution

- `Healthy`: 520
- `Gut Dysbiosis`: 226
- `Inflammation Risk`: 149
- `Metabolic Syndrome`: 105

#### Diet Type Distribution

- `Western`: 217
- `High Carb`: 210
- `High Protein`: 204
- `Vegetarian`: 201
- `Balanced`: 168

### 4.5 Numeric Ranges Observed

These are the observed ranges in the current CSV and are useful for validation and dashboard display logic.

| Field | Min | Mean | Max |
|---|---:|---:|---:|
| `age` | 20.000 | 44.830 | 69.000 |
| `bmi` | 10.200 | 27.408 | 42.800 |
| `faecalibacterium` | 0.000 | 0.521 | 1.000 |
| `akkermansia` | 0.000 | 0.478 | 0.998 |
| `bacteroides` | 0.002 | 0.499 | 0.999 |
| `butyrate` | 0.010 | 4.920 | 10.000 |
| `acetate` | 0.030 | 5.076 | 10.000 |
| `propionate` | 0.010 | 5.114 | 10.000 |

### 4.6 Important Dataset Notes

- `patient_id` must not be used as a predictive feature.
- `diet_type` is categorical and will require encoding for modeling.
- The target classes are imbalanced, with `Healthy` being the majority class.
- The dataset is suitable for MVP prototyping, architecture design, and model pipeline development.
- This dataset should not yet be treated as clinically validated real-world training data.
- Some values and distributions appear synthetic or simulated, which is acceptable for an MVP but not sufficient for medical-grade claims.

## 5. MVP Objective

The MVP must demonstrate that the platform can:

- accept microbiome, metabolite, BMI, age, and diet inputs
- classify a patient into a health condition category
- generate a recommendation based on the predicted condition
- display results in an interpretable dashboard
- preserve a structure that can later be retrained using real lab and clinical data

## 6. Functional Requirements

### 6.1 Requirement Group A: Data Ingestion

The system must ingest structured records that include:

- patient demographic inputs
- anthropometric inputs
- microbiome markers
- metabolite markers
- dietary profile inputs

For the current MVP dataset, the required input features are:

- `age`
- `bmi`
- `diet_type`
- `faecalibacterium`
- `akkermansia`
- `bacteroides`
- `butyrate`
- `acetate`
- `propionate`

The system must also accept:

- `condition` as the target label during training

#### Current MVP Ingestion Assumption

For the first implementation, ingestion should start from the existing CSV dataset.

This implies:

- the initial code should load the dataset from a `.csv` file
- preprocessing should be built around the current CSV schema
- training and evaluation should operate on this CSV as the initial source of truth
- future upstream systems may later produce this CSV automatically from lab, survey, or application data

### 6.2 Requirement Group B: Health Profiling / Classification Model

#### First Model Requirement

Build a classification model with:

- Input:
  - microbiome markers
  - metabolite markers
  - BMI
  - diet type
  - age
- Output:
  - `condition`

#### Target Classes

The model must predict one of the following:

- `Healthy`
- `Inflammation Risk`
- `Gut Dysbiosis`
- `Metabolic Syndrome`

#### Modeling Notes

- `patient_id` must be excluded from training.
- `diet_type` must be encoded appropriately.
- Model evaluation should prioritize class-aware metrics such as macro F1, precision, recall, and confusion matrix review rather than raw accuracy alone.
- Because the dataset is imbalanced, evaluation should explicitly assess minority class performance.
- The first model can start with a practical baseline such as logistic regression, random forest, gradient boosting, or XGBoost.
- The MVP should optimize for explainability and robustness over premature complexity.

### 6.3 Requirement Group C: Recommendation Engine

#### Recommendation Engine Goal

After classification, the system must map the predicted condition to a food-based intervention recommendation.

#### Initial Recommendation Logic

Map condition to intervention as follows:

- `Inflammation Risk`
  - Recommend high-fiber foods
  - Recommend prebiotic-focused dietary changes

- `Metabolic Syndrome`
  - Recommend lower-carb dietary approach
  - Recommend strategies intended to improve `akkermansia`

- `Gut Dysbiosis`
  - Recommend diversity-focused dietary protocol
  - Emphasize broader microbiome-supportive dietary diversity

- `Healthy`
  - Recommend maintenance guidance
  - Reinforce current positive habits and preventive nutrition

#### Recommendation Engine Design Principle

The initial recommendation engine should be rule-based.

This is aligned with the concept note, which explicitly frames the early recommendation layer as a rule-based system mapping biological profiles to food-based interventions.

Later versions may introduce:

- ranking models
- personalization layers
- adaptive recommendations using longitudinal outcomes
- integration with real-world response data

### 6.4 Requirement Group D: Dashboard Prototype

The MVP dashboard must present outputs in a way that is understandable to both product stakeholders and future users.

#### Required Dashboard Elements

- Gut health score
- Risk indicators
- Personalized diet recommendations

#### Recommended Dashboard Sections

- Patient summary
  - age
  - BMI
  - diet type

- Biomarker summary
  - microbiome marker values
  - metabolite values

- Predicted condition
  - class label
  - optional confidence or probability score

- Risk indicators
  - inflammation-related risk
  - dysbiosis-related risk
  - metabolic risk

- Gut health score
  - a composite score derived from relevant biomarkers and model outputs

- Personalized recommendations
  - recommended dietary protocol
  - rationale tied to the biomarker/profile pattern

#### Dashboard Purpose

The dashboard is not only a visualization layer. It is the demonstration surface for the end-to-end MVP:

- input data
- model classification
- rules-based intervention mapping
- user-readable interpretation

## 7. Strategic Product Notes

This dataset is intentionally structured like a real clinical dataset. That is important because it allows the team to keep the product architecture stable while improving the data quality over time.

### Architecture Continuity Requirement

Later, the system should be able to:

- swap in real lab data
- retrain models
- maintain the same architecture

This means the schema and pipeline design should be treated as durable assets.

### Practical Implication

The current MVP should be designed so that future upgrades do not require a full rebuild. The following layers should remain separable:

- data ingestion
- preprocessing and feature engineering
- classification model
- recommendation engine
- dashboard / application layer

## 8. Context From the Concept Note PDF

The concept note describes the MVP as an AI-driven Food as Medicine platform that combines:

- biological diagnostics
- dietary intelligence
- personalized nutritional interventions

It states that the MVP should demonstrate the ability to:

- analyze biomarker and lifestyle inputs
- generate an inflammation and gut-health profile
- recommend personalized food-based interventions
- track outcomes over time

### Core Components Listed in the PDF

1. Data ingestion layer
   - integration of metabolomics markers, microbiome data, dietary intake, antibiotic history, and lifestyle inputs
2. Health profiling engine
   - generation of an inflammation and dysbiosis profile
3. Decision and recommendation engine
   - rule-based mapping from biological profile to intervention
4. User interface / dashboard
   - capture inputs, deliver recommendations, and track adherence
5. Longitudinal data tracking
   - monitoring biomarkers, adherence, symptoms, and outcome changes over time

### Pilot Scope Mentioned in the PDF

- 500 to 1,000 pilot participants
- diagnostic profiling plus dietary intervention protocol
- continuous data capture and outcome tracking
- structured training data generation for future AI model development

### Platform Requirements Mentioned in the PDF

- secure health data ingestion and storage
- bioinformatics pipelines for biomarker and microbiome data
- feature engineering for health risk scoring
- rule-based recommendation engine in the initial stage
- scalable architecture for later machine learning expansion
- data privacy, consent management, and anonymization protocols

### Expected Outcome Mentioned in the PDF

A working prototype demonstrating:

- diagnostics
- AI-driven health profiling
- personalized nutrition protocol
- outcome tracking

It also emphasizes generation of a foundational dataset for future, more advanced AI models.

## 9. Context From the Presentation Deck

The presentation expands the MVP into a broader strategic platform narrative. The requirements below are not all mandatory for the first prototype, but they define the intended direction and should be preserved for future planning.

### 9.1 Problem Framing

The deck frames the platform around a health crisis driven by:

- antibiotic overuse
- gut dysbiosis
- chronic inflammation
- non-communicable disease risk

The platform thesis is that this cascade is:

- measurable
- predictable
- reversible through food

### 9.2 Scientific Anchors Referenced in the Deck

The deck cites a multiomics and microbiome evidence base to support:

- early metabolic dysfunction detection
- shared inflammatory signatures across diseases
- microbiome disruption following antibiotic exposure
- reversibility of functional microbiome loss through targeted intervention

For the MVP requirements, the important implication is that:

- multiomics plus diet is the intended scientific basis
- the system is expected to evolve beyond a simple classifier into a broader precision nutrition platform

### 9.3 Platform Vision in the Deck

The deck describes a three-pillar platform:

1. Multiomics diagnostics
   - targeted metabolomics panel
   - gut microbiome profiling
   - antibiotic exposure history questionnaire
   - AI-generated inflammation and dysbiosis profile
   - microbiome resilience score and NCD risk trajectory

2. Food-based therapy
   - elimination of dietary inflammagens
   - culturally specific fermented foods
   - synbiotic and postbiotic formulations
   - longitudinal monitoring

3. Education and dissemination
   - clinician interpretation training
   - multilingual consumer content
   - policy and publication support

### 9.4 MVP Program Shape in the Deck

The deck describes a flow of:

1. Recruit participants
2. Screen using metabolomics and microbiome profiling
3. Analyze with AI-generated profiles and risk scores
4. Prescribe a food protocol
5. Monitor outcomes over time

This aligns directly with the MVP requirements in this document.

## 10. Recommended MVP Architecture

The implementation should be modular.

### 10.1 Data Layer

Responsibilities:

- store structured patient and biomarker data
- validate schema
- preserve anonymized records
- support CSV-based loading as the first operational data interface

#### Immediate Data Layer Requirement

Until a broader application or lab integration exists, the system should assume that the model consumes data from a CSV dataset in the current schema.

In practical terms, this means the first code version should be able to:

- load the existing CSV file
- validate required columns
- separate features from labels
- prepare the dataset for model training and later inference

### 10.2 Feature Engineering Layer

Responsibilities:

- encode categorical variables such as `diet_type`
- normalize or scale numerical variables where appropriate
- prepare model-ready input matrices

### 10.3 Modeling Layer

Responsibilities:

- train the condition classifier
- evaluate performance
- save and load trained models
- support retraining when improved data becomes available

### 10.4 Recommendation Layer

Responsibilities:

- map predicted conditions to interventions
- provide human-readable rationale
- remain easy to update independently of the ML model

### 10.5 Dashboard / Application Layer

Responsibilities:

- capture or display patient inputs
- present predictions and scores
- display recommendations
- support future tracking and longitudinal views

## 11. Scoring Requirements

The dashboard must include a gut health score. The exact scoring formula is not yet fixed, but the score should likely combine:

- microbiome markers
- metabolite markers
- BMI or metabolic context
- predicted risk state

### Score Design Requirements

- easy to interpret
- stable enough for demo use
- modifiable later when real clinical validation is available
- separated from the classifier so it can evolve independently

## 12. Risk Indicator Requirements

The dashboard must present risk indicators that are understandable and actionable.

Recommended indicators:

- inflammation-related risk
- gut dysbiosis risk
- metabolic risk

These indicators may initially be derived from:

- predicted class probabilities
- heuristic rules from biomarker values
- composite scoring logic

## 13. Personalization Requirements

The MVP recommendations should be personalized at least by:

- predicted condition
- diet type
- biomarker pattern
- metabolic context such as BMI

The first implementation can remain rule-based while still presenting itself as personalized, provided the rules are anchored to the patient-specific input profile.

## 14. Non-Functional Requirements

Even at MVP stage, the following should be documented as design requirements:

- structured and clean data schema
- reproducible model training pipeline
- modular architecture
- basic explainability of outputs
- ability to replace synthetic/demo data with real data later
- privacy-aware handling of patient records
- support for anonymization and consent workflows in future versions

## 15. Known Limitations and Constraints

### 15.1 Current Data Limitations

- The current dataset is adequate for prototyping but not for clinical validation.
- Observed values suggest the dataset is likely synthetic or simulated.
- The class imbalance means naive accuracy may be misleading.
- No longitudinal records are present in the current CSV.
- No antibiotic history field is present in the current CSV, even though the concept note expects it later.
- No symptom, adherence, medication, or outcome-tracking fields are present yet.

### 15.2 MVP Boundary

The first version should not attempt to solve:

- clinical diagnosis
- treatment claims
- medical-grade personalization
- causal inference from the current data

The first version should instead demonstrate:

- architecture
- data flow
- classification capability
- rule-based intervention mapping
- dashboard usability

## 16. Immediate Build Priorities

The implementation order should be:

1. Build the first classification model
2. Implement the rule-based recommendation engine
3. Create the dashboard prototype

### 16.1 Build Priority 1: Classification Model

Required outcome:

- predict `condition` from structured inputs

Suggested first-pass input set:

- `age`
- `bmi`
- `diet_type`
- `faecalibacterium`
- `akkermansia`
- `bacteroides`
- `butyrate`
- `acetate`
- `propionate`

### 16.2 Build Priority 2: Recommendation Engine

Required outcome:

- convert predicted condition into a food intervention plan

Initial rule set:

- `Inflammation Risk` -> high fiber, prebiotics
- `Metabolic Syndrome` -> low carb, improve `akkermansia`
- `Gut Dysbiosis` -> diversity-focused diet
- `Healthy` -> maintenance and preventive guidance

### 16.3 Build Priority 3: Dashboard Prototype

Required outcome:

- a user-facing or stakeholder-facing screen showing scores, risks, and recommendations

Minimum contents:

- gut health score
- risk indicators
- personalized diet recommendations
- biomarker summary
- predicted condition

## 17. Future Expansion Requirements

When the platform matures, it should be able to support:

- real metabolomics panels
- real microbiome profiling pipelines
- antibiotic exposure history
- lifestyle and symptom tracking
- longitudinal monitoring
- clinician-facing views
- consumer-facing views
- improved personalization models
- retraining on real cohorts

## 18. Final Requirement Statement

The Food as Medicine MVP must function as a structured prototype of a clinical-style precision nutrition platform.

At minimum, it must:

- use the current structured dataset schema
- train a classifier that predicts `condition`
- map each predicted condition to a food-based intervention
- display outputs in a dashboard with scores and risk indicators
- preserve a modular architecture so real clinical data can replace the current demo dataset later

The MVP is therefore both:

- a product prototype
- a data and model architecture prototype for future clinical-scale development
