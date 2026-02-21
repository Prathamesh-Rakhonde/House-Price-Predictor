import streamlit as st
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
st.title("🏠 California House Price Predictor")
st.write("""
This app uses **Machine Learning (Random Forest)** to predict house prices in California. 
Adjust the sliders on the left to see how prices change!
""")

@st.cache_resource
def get_model() :
    data = fetch_california_housing()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['Price'] = data.target

    X = df.drop('Price',axis=1)
    y = df['Price']

    X_train, X_test , y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

    model = RandomForestRegressor(n_estimators = 50, random_state = 42)
    model.fit(X_train, y_train)

    return model

with st.spinner('Training the AI...') :
    model = get_model()

st.sidebar.header("Specify House Details")

med_inc = st.sidebar.slider("Median Income (in $10k)", 0.5, 15.0, 3.0)
house_age = st.sidebar.slider("House Age (Years)", 1, 52, 20)
ave_rooms = st.sidebar.slider("Average Rooms", 1, 10, 5)
ave_bedrms = st.sidebar.slider("Average Bedrooms", 1, 5, 1)
population = st.sidebar.slider("Population", 10, 5000, 1000)
ave_occup = st.sidebar.slider("Average Occupancy", 1.0, 10.0, 3.0)
latitude = st.sidebar.slider("Latitude", 32.0, 42.0, 34.0)
longitude = st.sidebar.slider("Longitude", -124.0, -114.0, -118.0)

user_data = {
    'MedInc': med_inc,
    'HouseAge': house_age,
    'AveRooms': ave_rooms,
    'AveBedrms': ave_bedrms,
    'Population': population,
    'AveOccup': ave_occup,
    'Latitude': latitude,
    'Longitude': longitude
}

input_df = pd.DataFrame([user_data])

st.subheader("User Input :")
st.write(input_df)

if st.button("Predict Price") :
    prediction = model.predict(input_df)
    price = prediction[0] * 100000
    st.success(f"💰 Estimated House Price: ${price:,.2f}")

st.subheader("📍 Location of the Prediction")

map_data = pd.DataFrame({'lat': [34.0], 'lon': [-118.0]})
st.map(map_data)