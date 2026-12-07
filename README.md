# Apartment Rental Price Prediction

IS 6114 Data Analytics | 2026/2027, first semester. Academic project using the UCI Apartment for Rent Classified 10K dataset.

## Overview
Predict historical monthly US apartment asking rents and investigate their associations with size, geography and amenities. Final sample: 9,878 listings. Random Forest held-out MAE $267.90, RMSE $464.41, R² 0.7607. Not a current market appraisal.

## Reproduce
Python 3.13.5; run from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python 02_data_wrangling_10K.py
python 03_eda_10K.py
python 04_statistical_analysis_10K.py
python 05_machine_learning_10K.py
python verify_results.py
```

The ML script performs grouped cross-validation; runtime varies. Results can differ slightly across platforms. The split signature excludes the target. Model selection uses training CV, not the test set. Load only trusted joblib files.

## Files
- Root CSVs: raw, cleaned and final analysis data; cleaning audit.
- Scripts 02–05: cleaning, EDA, statistical analysis and ML.
- `eda_10K/`, `statistics_10K/`, `ml_10K/`: generated artifacts, including trained model.
- `Apartment_Rental_Price_Report.pdf`: report (fill names/IDs and GitHub URL before submission).
- `DATA_LICENSE.md`: original data attribution and license.

## Publish
Create an empty public repository on GitHub, then run the commands below from this folder. Replace OWNER and REPO with actual values.

```bash
git init
git add .
git commit -m "Add reproducible rental price analysis"
git branch -M main
git remote add origin https://github.com/OWNER/REPO.git
git push -u origin main
```

Review the files before publishing and confirm public access. No repository has been created or pushed by this package.

## Citation
Apartment for Rent Classified [Dataset]. (2019). UCI Machine Learning Repository. https://doi.org/10.24432/C5X623 (CC BY 4.0).

## Update report cover
Edit `cover_details.json` with the three student names/IDs and public repository URL, then run `python generate_report.py` from the repository root to regenerate the PDF.
