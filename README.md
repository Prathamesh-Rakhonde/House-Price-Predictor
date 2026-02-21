# House-Price-Predictor

# 🏠 California House Price Predictor

An interactive Machine Learning web application that predicts real estate prices in California. 

This project takes a raw dataset, trains a **Random Forest Regressor** to find complex, non-linear patterns in the housing market, 
and serves the model through a user-friendly Streamlit dashboard.

## ✨ Features
* **Interactive UI:** Users can adjust 8 different housing metrics (Income, Age, Rooms, Population, etc.) using custom sliders.
* **Real-Time Predictions:** The Random Forest model instantly calculates and returns the estimated house price based on user input.
* **Geospatial Mapping:** Automatically updates a visual map showing the exact location of the property based on the selected Latitude and Longitude.
* **Optimized UX:** Housing metrics like "Rooms" and "Bedrooms" are strictly formatted as integers for a more logical user experience.

## 🛠️ Tech Stack
* **Language:** Python
* **Frontend/Deployment:** Streamlit
* **Data Manipulation:** Pandas
* **Machine Learning:** Scikit-Learn (`RandomForestRegressor`, `train_test_split`)

## 🧠 Machine Learning Approach
Initially, a **Linear Regression** model was trained as a baseline, achieving an R² score of ~0.58. 
Because real estate pricing is highly non-linear (e.g., the relationship between neighborhood income, location, 
and property age), the model was upgraded to a **Random Forest Ensemble**. 

By building 50 decision trees (`n_estimators=50`), the model successfully captured these complex patterns and improved the prediction accuracy significantly. 
Feature importance analysis revealed that **Median Income** and **Location (Lat/Lon)** were the strongest drivers of price.

## 🚀 How to Run Locally

1. Clone this repository to your local machine.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
