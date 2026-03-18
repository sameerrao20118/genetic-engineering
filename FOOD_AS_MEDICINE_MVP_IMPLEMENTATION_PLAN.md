# Food as Medicine MVP Implementation Plan

## 1. Objective

This document translates the MVP requirements into an execution plan for building the first working version of the Food as Medicine platform.

The immediate objective is to build a CSV-driven prototype that can:

1. load the current structured dataset
2. train a classification model that predicts `condition`
3. map the predicted condition to a food-based recommendation
4. display the result in a simple dashboard
5. preserve a modular architecture so the same system can later be retrained on real lab and clinical data

## 2. What We Are Solving

The current ask is to implement the first usable product layer around the existing MVP dataset.

The current data has already been converted into a `.csv` file and should be treated as the canonical machine-readable input for the first build:

- dataset: `/Users/sameera/Downloads/food_medicine_mvp_dataset.csv`

The first version should solve three core problems:

1. multiclass health condition classification
2. rule-based diet recommendation generation
3. user-facing output presentation through a dashboard

## 3. Recommended MVP Technical Approach

### 3.1 Stack

The simplest and most pragmatic first build is:

- Language: Python 3.11+
- Data processing: `pandas`, `numpy`
- Modeling: `scikit-learn`
- Serialization: `joblib`
- Visualization / dashboard: `streamlit`
- Validation / schema checks: lightweight Python validation or `pydantic`
- Testing: `pytest`

### 3.2 Why This Stack

This stack is appropriate for the first build because it:

- works well with CSV input
- is fast to implement
- supports end-to-end experimentation
- is easy to refactor later into an API or production architecture
- avoids premature infrastructure complexity

### 3.3 Modeling Strategy

The first model should be a classical tabular multiclass classifier, not a deep learning model.

Recommended model sequence:

1. Logistic Regression baseline
2. Random Forest baseline
3. Gradient Boosting or XGBoost if needed

Reasoning:

- the dataset is small enough for tabular ML
- interpretability matters
- the goal is reliable MVP behavior, not model novelty

## 4. Scope of the First Implementation

### 4.1 In Scope

- CSV ingestion
- schema validation
- preprocessing
- multiclass classification model
- model evaluation
- saved model artifact
- inference pipeline
- rule-based recommendation engine
- gut health score
- risk indicators
- simple dashboard

### 4.2 Out of Scope for Version 1

- real clinical validation
- clinician workflow integration
- live lab integrations
- longitudinal tracking engine
- user authentication
- consent workflow UI
- API hardening
- medical decision support claims

## 5. Success Criteria

The MVP should be considered successful when it can do the following end to end:

1. load the CSV without manual cleanup
2. train a model using the defined schema
3. predict one of the four target classes:
   - `Healthy`
   - `Inflammation Risk`
   - `Gut Dysbiosis`
   - `Metabolic Syndrome`
4. generate a recommendation from the predicted class
5. display biomarkers, predicted condition, gut health score, risk indicators, and diet guidance in a dashboard
6. allow the same pipeline to be reused when better data becomes available later

Recommended evaluation outputs:

- macro F1
- weighted F1
- precision and recall by class
- confusion matrix

## 6. Proposed Repository Structure

```text
/Users/sameera/code/geneticEngineering
├── FOOD_AS_MEDICINE_MVP_REQUIREMENTS.md
├── FOOD_AS_MEDICINE_MVP_IMPLEMENTATION_PLAN.md
├── data/
│   └── README.md
├── artifacts/
│   ├── model.joblib
│   ├── preprocessor.joblib
│   └── metrics.json
├── src/
│   └── food_as_medicine/
│       ├── config.py
│       ├── data/
│       │   ├── loader.py
│       │   ├── schema.py
│       │   ├── validate.py
│       │   └── preprocess.py
│       ├── models/
│       │   ├── train.py
│       │   ├── evaluate.py
│       │   ├── predict.py
│       │   └── pipeline.py
│       ├── scoring/
│       │   └── gut_health.py
│       ├── recommendations/
│       │   └── rules.py
│       └── app/
│           └── dashboard.py
├── tests/
│   ├── test_loader.py
│   ├── test_preprocess.py
│   ├── test_recommendations.py
│   └── test_scoring.py
├── pyproject.toml
└── README.md
```

## 7. Implementation Phases

### Phase 0: Project Setup

### Goal

Set up the project so the model, recommendation engine, and dashboard can be developed in a maintainable way.

### Tasks

- create the repository structure
- define Python dependencies
- create a `src`-based package layout
- add a `README.md` with local run instructions
- create a configurable path for the input CSV

### Deliverables

- working Python project structure
- dependency file
- local run instructions

### Phase 1: Data Contract and Ingestion

### Goal

Make the CSV the first-class source of truth for the codebase.

### Input Schema

The training dataset is expected to contain:

- `patient_id`
- `age`
- `bmi`
- `diet_type`
- `faecalibacterium`
- `akkermansia`
- `bacteroides`
- `butyrate`
- `acetate`
- `propionate`
- `condition`

### Tasks

- implement CSV loader
- validate required columns
- ensure numeric fields are parsed correctly
- ensure categorical fields are normalized consistently
- exclude `patient_id` from training features
- detect and report missing or invalid values

### Deliverables

- `loader.py`
- `validate.py`
- schema checks
- clean dataframe returned to downstream code

### Phase 2: Preprocessing and Feature Pipeline

### Goal

Convert the raw CSV into a model-ready feature matrix.

### Tasks

- separate features and labels
- define numeric features:
  - `age`
  - `bmi`
  - `faecalibacterium`
  - `akkermansia`
  - `bacteroides`
  - `butyrate`
  - `acetate`
  - `propionate`
- define categorical features:
  - `diet_type`
- one-hot encode `diet_type`
- optionally scale numeric features for linear models
- wrap preprocessing in a reusable `scikit-learn` pipeline

### Deliverables

- `preprocess.py`
- reusable preprocessing pipeline
- consistent feature ordering for training and inference

### Phase 3: Baseline Model Training

### Goal

Train the first working multiclass classifier.

### Tasks

- create stratified train / validation / test split
- train a logistic regression baseline
- train a random forest baseline
- compare results
- optionally evaluate a stronger tree-based model if needed
- choose one model as the MVP default

### Recommended Model Selection Logic

- start with the simplest model that gives stable multiclass performance
- prefer explainability and repeatability over minor metric gains
- only introduce more complex models if the baseline is clearly insufficient

### Deliverables

- `train.py`
- `pipeline.py`
- saved model artifact
- saved preprocessing artifact

### Phase 4: Model Evaluation

### Goal

Measure whether the classifier is usable for the MVP.

### Tasks

- compute macro F1
- compute weighted F1
- compute precision and recall per class
- generate confusion matrix
- inspect class-specific failure patterns
- document which classes the model confuses most often

### Deliverables

- `evaluate.py`
- `metrics.json`
- evaluation summary in terminal or markdown output

### Acceptance Standard

The first accepted model should:

- predict all four classes
- avoid collapsing into majority-class behavior
- produce interpretable evaluation output for future iteration

### Phase 5: Inference Pipeline

### Goal

Make the trained model usable on new patient inputs.

### Tasks

- build a prediction function that accepts a single patient record
- run the same preprocessing used in training
- return:
  - predicted class
  - class probabilities if supported
  - metadata needed for scoring and dashboard display

### Deliverables

- `predict.py`
- stable inference interface for dashboard integration

### Phase 6: Recommendation Engine

### Goal

Translate the predicted condition into a practical food-based intervention.

### Initial Rules

- `Inflammation Risk` -> high fiber, prebiotics
- `Metabolic Syndrome` -> lower carb, improve `akkermansia`
- `Gut Dysbiosis` -> diversity-focused diet
- `Healthy` -> maintenance guidance

### Tasks

- implement a rule-based recommendation map
- attach a short rationale to each recommendation
- optionally personalize wording using `diet_type`, `bmi`, and biomarker values
- keep the recommendation layer separate from the ML layer

### Deliverables

- `rules.py`
- recommendation output object for dashboard display

### Phase 7: Gut Health Score and Risk Indicators

### Goal

Provide a simple interpretable health summary for the dashboard.

### MVP Scoring Approach

The first score should be heuristic and transparent, not clinically positioned.

Suggested initial logic:

- positive contributors:
  - `faecalibacterium`
  - `akkermansia`
  - `butyrate`
- neutral/contextual contributors:
  - `acetate`
  - `propionate`
- penalty/context contributors:
  - elevated BMI
  - high predicted risk class

### Suggested Output

- gut health score from 0 to 100
- inflammation risk indicator
- dysbiosis risk indicator
- metabolic risk indicator

### Tasks

- define a normalized scoring formula
- make the formula configurable
- ensure the score is deterministic
- expose the subcomponents for dashboard explanation

### Deliverables

- `gut_health.py`
- score and risk-indicator helpers

### Phase 8: Dashboard Prototype

### Goal

Build a stakeholder-facing interface that proves the full flow.

### Recommended Tool

Use `streamlit` for the first version.

### Dashboard Inputs

- age
- BMI
- diet type
- faecalibacterium
- akkermansia
- bacteroides
- butyrate
- acetate
- propionate

### Dashboard Outputs

- predicted condition
- confidence or probability scores
- gut health score
- risk indicators
- personalized recommendation
- biomarker summary

### Suggested Layout

1. Input form
2. Patient profile summary
3. Biomarker cards
4. Prediction panel
5. Gut health score panel
6. Risk indicators
7. Recommendation section

### Deliverables

- `dashboard.py`
- locally runnable UI

### Phase 9: Testing and Quality Checks

### Goal

Ensure the MVP is stable enough to demo and iterate on.

### Tests to Implement

- loader test for required columns
- preprocessing test for feature consistency
- recommendation test for each condition mapping
- score test for deterministic output
- smoke test for a sample end-to-end prediction

### Deliverables

- `pytest` test suite
- basic regression protection for future changes

### Phase 10: Documentation and Handoff

### Goal

Make the MVP reusable after the first build.

### Tasks

- document how to train the model
- document how to run the dashboard
- document how to swap the dataset file later
- document model limitations clearly
- document which parts are heuristic versus learned

### Deliverables

- updated `README.md`
- reproducible local workflow

## 8. Execution Order

The recommended build order is:

1. project setup
2. CSV ingestion and validation
3. preprocessing pipeline
4. baseline training and evaluation
5. inference wrapper
6. rule-based recommendation engine
7. gut health score
8. dashboard
9. tests and cleanup

This order minimizes rework because the dashboard should depend on a stable inference contract, not the other way around.

## 9. Key Design Decisions

### 9.1 Use the CSV as the Primary Interface

Do not start by designing around PDFs, slides, or manual entry alone. The first reliable system should be built around the CSV schema already available.

### 9.2 Keep ML and Recommendations Separate

The classifier predicts the condition. The recommendation layer interprets that result and returns the intervention. This separation makes later upgrades much easier.

### 9.3 Avoid Overfitting the MVP

The current dataset is small and likely synthetic. Do not over-engineer the model or present it as clinically validated.

### 9.4 Design for Schema Stability

The architecture should assume that real data will later arrive in a similar tabular form. That is the main reason the current MVP schema is valuable.

## 10. Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Synthetic-like data patterns | model may not generalize | position as prototype only; keep architecture reusable |
| Class imbalance | majority-class bias | use stratified splits and macro F1 |
| Feature drift in future real data | inference failures later | enforce schema validation and configurable preprocessing |
| Score credibility risk | misleading interpretation | keep scoring heuristic and transparent |
| Tight coupling between UI and model code | slower future changes | isolate inference and recommendation layers |

## 11. Estimated Build Sequence by Work Session

### Session 1

- create project structure
- wire CSV loading
- implement validation
- implement preprocessing

### Session 2

- train first baseline models
- evaluate results
- save artifacts

### Session 3

- build prediction wrapper
- implement recommendation rules
- implement gut health score

### Session 4

- build dashboard
- add tests
- finalize documentation

## 12. Definition of Done

The first implementation is done when a user can:

1. run the app locally
2. load or enter a patient-like record matching the schema
3. generate a condition prediction
4. view a gut health score and risk indicators
5. receive a rule-based dietary recommendation

And the developer can:

1. retrain the model from the CSV
2. reproduce evaluation metrics
3. replace the dataset later without rewriting the architecture

## 13. Recommended Immediate Next Step

The next practical step is to start implementation with:

1. repository scaffolding
2. CSV loader and schema validator
3. preprocessing pipeline
4. baseline training script

That sequence creates the minimum foundation required for everything else in the MVP.
