# Predicting asking rent for apartments 

Project for IS 6114 Data Analytics, first semester 2026/27. Based on the "Apartment for Rent Classified 10K" data available from UCI.

## Description 
Build models of the asking monthly rental price for apartments in the USA. Examine relationships of price with other factors such as area, location, number of rooms. 9,878 observations remained after data wrangling. On the hold-out test sample, Random Forest achieved a MAE of $267.90, RMSE $464.41, R-squared 0.7607. This should not be taken as indicative of current rents.

## To run 
Requires Python 3.13.5. All commands to be run at top level of the project.

```bash 
python -m venv .venv 
source .venv/bin/activate (.venv\Scripts\activate on Windows) 
python -m pip install -r requirements.txt 
python 02_data_wrangling_10K.py 
python 03_eda_10K.py 
python 04_statistical_analysis_10K.py 
python 05_machine_learning_10K.py 
python verify_results.py 
``` 

05 will take some time as it does a number of grouped CVs. Values obtained may vary slightly with the computing environment. Note the hash is over all variables other than price. Training data only (grouped CV) has been used to choose the best model. Only open .joblib files if you know their provenance.

## Contents 
- Several .csv files: starting data, intermediate data after some cleaning steps, final data used for modelling and summary of data removal.
- 02 to 05: data wrangling, EDA, statistics and modelling respectively.
- Folders eda_10K, statistics_10K, ml_10K contain outputs of these, including the .joblib file for the final model.
- Apartment_Rental_Price_Report.pdf, to be completed with names and student IDs of all authors and address of GitHub site.
- DATA_LICENSE.md describes source and licensing. 

## Upload to GitHub 
First set up a new empty public repository. Then, from top level of project: 

```bash 
git init 
git add . 
git commit -m 'Initial commit' 
git branch -M main 
git remote add origin https://github.com/OWNER/REPO.git 
git push -u origin main 
``` 

```bash 
python generate_report.py 
``` 
