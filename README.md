# Predicting Hotel Booking Cancellations

Machine Learning group project — MSc 2 DSBA
Authors: MOHSEN Ahmad and IGUERBOUCHENE Walid

## Goal

Predict, at the moment of booking, whether a hotel booking will be cancelled, so that the hotel revenue manager can decide how many rooms to overbook.

- Task: binary classification
- Target: `is_canceled` (1 = cancelled, 0 = not cancelled)
- One row = one booking
- Main metric: PR-AUC (cancellations are the minority class, 27.7%)

## Data

Antonio, N., de Almeida, A. and Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126

Two hotels in Portugal, 119,390 bookings, arrival dates from July 2015 to August 2017. The data are anonymised by the authors.

Put the file `hotel_bookings.csv` in the root folder of the repository.

## Main results

| Model | PR-AUC (cross-validation) |
|---|---|
| Baseline (majority class) | 0.277 |
| k-NN (k = 51, Manhattan)* | 0.615 ± 0.013 |
| Logistic regression | 0.678 ± 0.008 |
| SVM (RBF kernel)* | 0.680 ± 0.008 |
| Pruned decision tree | 0.703 ± 0.004 |
| Random Forest | 0.748 ± 0.007 |
| Stacking | 0.759 ± 0.002 |
| **LightGBM, tuned (selected)** | **0.766 ± 0.005** |

\* evaluated on a 10,000-row sample (3 folds); the others on the full training set (5 folds).

Selected model: tuned LightGBM with a decision threshold of 0.35 (chosen with a cost matrix).

- Nested cross-validation PR-AUC: 0.764 ± 0.004
- Test set (used once): PR-AUC 0.772, ROC-AUC 0.898, recall 0.774, precision 0.648

## Repository structure

```
├── ML_project_hotel_cancellations.ipynb   # full project, Milestones 1 to 7
├── preparation.py                         # data preparation functions
├── app.py                                 # minimal API (FastAPI)
├── requirements.txt                       # Python libraries
├── README.md
├── hotel_bookings.csv                     # data (to add)
└── final_model.joblib                     # saved model (created by the notebook)
```

## How to run the project

1. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. Put `hotel_bookings.csv` in the root folder.
3. Open `ML_project_hotel_cancellations.ipynb` (Jupyter or Google Colab) and run all cells. The random seed is 42, so the results are reproducible.
   - Section 1.2 creates `train.csv` and `test.csv` (80/20 split, stratified).
   - Section 7.4 creates `final_model.joblib` (pipeline + threshold).
   - Running the whole notebook takes about 30 to 45 minutes (SVM, k-NN, stacking and nested cross-validation are slow).

## How to run the API

The API needs `final_model.joblib`, created by section 7.4 of the notebook.

1. Start the API:
   ```
   uvicorn app:app --reload
   ```
2. Open http://127.0.0.1:8000/docs to test it in the browser, or send a booking:
   ```
   curl -X POST http://127.0.0.1:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"hotel": "City Hotel", "lead_time": 200, "arrival_date_year": 2016,
          "arrival_date_month": "May", "arrival_date_week_number": 20,
          "arrival_date_day_of_month": 12, "stays_in_weekend_nights": 1,
          "stays_in_week_nights": 3, "adults": 2, "children": 0, "babies": 0,
          "meal": "BB", "country": "PRT", "market_segment": "Online TA",
          "distribution_channel": "TA/TO", "is_repeated_guest": 0,
          "previous_cancellations": 0, "previous_bookings_not_canceled": 0,
          "reserved_room_type": "A", "deposit_type": "No Deposit", "agent": 9,
          "customer_type": "Transient", "adr": 120.0,
          "required_car_parking_spaces": 0, "total_of_special_requests": 0}'
   ```
3. The answer gives the probability of cancellation and the decision (threshold 0.35):
   ```
   {"probability": 0.83, "cancel_risk": true}
   ```
   (The probability depends on the saved model.)

`agent`, `company`, `children` and `country` are optional: a missing value means "no agent", "no company", 0 children and an unknown country.

Note: load the model with the same version of scikit-learn as the one used to train it. To check the version in Colab: `import sklearn; print(sklearn.__version__)`, then write it in `requirements.txt` (for example `scikit-learn==1.6.1`).

## Use of generative AI

We used Claude (Anthropic) to help write and debug the code, explain some methods and structure the report. All code was checked by the authors.
