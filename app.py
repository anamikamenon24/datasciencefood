import streamlit as st

from predict import predict_delivery_time


st.set_page_config(page_title="Dubai Delivery Time Predictor", page_icon=":rocket:", layout="centered")
st.title("Dubai Food Delivery Time Predictor")
st.write("Enter the order details to estimate delivery time in minutes.")

with st.form("prediction_form"):
    area = st.selectbox(
        "Area",
        ["Dubai Marina", "Downtown Dubai", "Business Bay", "Jumeirah", "Jumeirah Village Circle",
         "Dubai Silicon Oasis", "Al Barsha", "Deira"],
    )
    food_type = st.selectbox(
        "Food type",
        ["Burgers", "Pizza", "Fried chicken", "Grills", "Sandwiches", "Salads", "Seafood", "Desserts"],
    )
    time_of_day = st.selectbox("Time of day", ["Morning", "Lunch", "Afternoon", "Evening", "Late night"])
    distance_km = st.number_input("Distance (km)", min_value=0.1, max_value=100.0, value=5.0, step=0.1)
    items_in_order = st.number_input("Items in order", min_value=1, max_value=50, value=2, step=1)
    traffic_level = st.selectbox("Traffic level", ["Low", "Medium", "High"])
    weather = st.selectbox("Weather", ["Clear", "Extreme heat", "Sandstorm", "Rain", "Fog"])
    vehicle_type = st.selectbox("Vehicle type", ["Motorbike", "Car", "Bicycle"])
    submitted = st.form_submit_button("Predict delivery time")

if submitted:
    order = {
        "area": area,
        "food_type": food_type,
        "time_of_day": time_of_day,
        "distance_km": distance_km,
        "items_in_order": items_in_order,
        "traffic_level": traffic_level,
        "weather": weather,
        "vehicle_type": vehicle_type,
    }
    prediction = predict_delivery_time(order)
    st.success(f"Estimated delivery time: **{prediction:.1f} minutes**")
