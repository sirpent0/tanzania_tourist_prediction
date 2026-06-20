# Tanzania Tourism Expenditure Prediction

A machine learning project to predict how much a tourist will spend when visiting Tanzania, built for the [Zindi Tanzania Tourism Prediction Challenge](https://zindi.africa/competitions/tanzania-tourism-prediction).


## Problem Statement

Tanzania's tourism sector contributes ~17% to GDP and generates over $2.4 billion annually. This project builds a model that tour operators and the Tanzania Tourism Board can use to automatically estimate tourist expenditure before a visit.

**Target variable:** `total_cost` (in Tanzanian Shillings)  
**Evaluation metric:** Mean Absolute Error (MAE)

## Results

| Metric | Score |
|--------|-------|
| CV MAE (5-fold) | ~4,712,112 TZS |
| CV Std | ±326,032 TZS |


## Project Structure

```
├── Train.csv                          # Training data (4,809 rows)
├── Test.csv                           # Test data (1,601 rows)
├── SampleSubmission.csv               # Expected submission format
├── VariableDefinitions.csv            # Column descriptions
├── tanzania_tourism_prediction.ipynb  # Main notebook (fully commented)
└── submission.csv                     # Final predictions
```

## Dataset

6,476 rows of tourist expenditure data collected by the National Bureau of Statistics (NBS) of Tanzania across 7 departure points:

- Julius Nyerere International Airport
- Kilimanjaro International Airport
- Abeid Amani Karume International Airport
- Namanga, Tunduma, Mtukula and Manyovu border points

### Key Features

| Feature | Description |
|--------|-------------|
| `country` | Tourist's country of origin (105 unique countries) |
| `age_group` | Age bracket (1-24, 25-44, 45-64, 65+) |
| `travel_with` | Who they travelled with (Alone, Spouse, Friends, etc.) |
| `purpose` | Purpose of visit (Leisure, Business, VFR, etc.) |
| `main_activity` | Primary activity (Wildlife, Beach, Hunting, etc.) |
| `night_mainland` | Nights spent on mainland Tanzania |
| `night_zanzibar` | Nights spent in Zanzibar |
| `tour_arrangement` | Independent vs Package Tour |
| `package_*` | 7 binary columns for package inclusions |
| `payment_mode` | Cash, Credit Card, etc. |


## Approach

### 1. Exploratory Data Analysis
### 2. Preprocessing
### 3. Feature Engineering

| New Feature | How | Why |
|------------|-----|-----|
| `total_nights` | `night_mainland + night_zanzibar` | Total trip length |
| `total_people` | `total_female + total_male` | Group size |
| `nights_per_person` | `total_nights / total_people` | Trip intensity per individual |
| `has_zanzibar` | `night_zanzibar > 0` | Flags beach vs safari trip type |
| `package_count` | Sum of 7 package columns | Overall all-inclusive level |

### 4. Target Transformation
### 5. Model
**LightGBM Regressor** with 5-fold cross-validation and early stopping.
```python
params = {
    'objective': 'regression_l1',  # optimise directly for MAE
    'n_estimators': 1000,
    'learning_rate': 0.05,
    'num_leaves': 63,
    'min_child_samples': 20,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'reg_alpha': 0.1,
    'reg_lambda': 0.1,
    'random_state': 42,
}
```

### 6. Top Features by Importance

```
country                 ████████████████████  #1
nights_per_person       ████████████████      #2 (engineered)
night_mainland          ███████████████       #3
total_nights            ██████████████        #4
most_impressing         ███████████           #5
```
## Author

Built step by step as a learning project, walking through EDA → cleaning → feature engineering → model training → evaluation.
