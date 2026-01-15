import streamlit as st
import pickle
import numpy as np
import os

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="UV Radiation Risk Predictor ☀️",
    page_icon="☀️",
    layout="centered"
)

st.title("☀️ UV Radiation Risk Predictor")
st.write("City-based & Manual UV Risk Prediction using Machine Learning")

# -----------------------------
# Load Model & Label Encoder
# -----------------------------
if not os.path.exists("uv_model.pkl") or not os.path.exists("label_encoder.pkl"):
    st.error("❌ Model files not found. Train the model first.")
    st.stop()

model = pickle.load(open("uv_model.pkl", "rb"))
le = pickle.load(open("label_encoder.pkl", "rb"))

# st.success("✅ ML model loaded successfully")

# -----------------------------
# City-wise Weather Data
# Feature Order:
# [Latitude, Temperature, Humidity, WindSpeed, CloudCover, Ozone]
# -----------------------------
city_weather = {
    "Delhi":      [28.7, 17, 80, 7, 50, 112],
    "Mumbai":     [19.08, 27, 80, 24, 60, 120],
    "Bangalore":  [12.97, 28, 34, 11, 35, 85],
    "Chennai":    [13.08, 28, 61, 10, 11, 95],
    "Kolkata":    [22.6, 20, 42, 3, 0, 95],
    "Hyderabad":  [17.39, 29, 33, 11, 35, 90],
    "Pune":       [18.52, 28, 35, 7, 8, 85],
    "Ahmedabad":  [23.02, 27, 37, 12, 0, 90],
    "Jaipur":     [26.91, 22, 23, 5, 0, 95],
    "Chandigarh": [30.74, 17, 52, 13, 29, 90]
}

# -----------------------------
# Sidebar Controls
# -----------------------------
st.sidebar.header("⚙️")

mode = st.sidebar.radio(
    "Choose Input Type",
    ["City-based", "Manual (Sliders)"]
)

# -----------------------------
# CITY MODE
# -----------------------------
if mode == "City-based":
    st.sidebar.header("🏙 Select City")

    city = st.sidebar.selectbox(
        "Choose a city",
        list(city_weather.keys())
    )

    latitude, temperature, humidity, wind_speed, cloud_cover, ozone = city_weather[city]

    st.subheader(f"📍 Weather Parameters for {city}")

    st.write(f"🌍 Latitude: **{latitude}**")
    st.write(f"🌡 Temperature (°C): **{temperature}**")
    st.write(f"💧 Humidity (%): **{humidity}**")
    st.write(f"🌬 Wind Speed (km/h): **{wind_speed}**")
    st.write(f"☁️ Cloud Cover (%): **{cloud_cover}**")
    st.write(f"🧪 Ozone (DU): **{ozone}**")

# -----------------------------
# MANUAL SLIDER MODE
# -----------------------------
else:
    st.sidebar.header("🎚 Manual Weather Input")

    latitude = st.sidebar.slider("🌍 Latitude", -90.0, 90.0, 20.0)
    temperature = st.sidebar.slider("🌡 Temperature (°C)", 0.0, 55.0, 30.0)
    humidity = st.sidebar.slider("💧 Humidity (%)", 0.0, 100.0, 50.0)
    wind_speed = st.sidebar.slider("🌬 Wind Speed (km/h)", 0.0, 60.0, 10.0)
    cloud_cover = st.sidebar.slider("☁️ Cloud Cover (%)", 0.0, 100.0, 30.0)
    ozone = st.sidebar.slider("🧪 Ozone (DU)", 200.0, 500.0, 300.0)

    st.subheader("📍 Manual Input Values Selected")

    st.write(f"🌍 Latitude: **{latitude}**")
    st.write(f"🌡 Temperature: **{temperature}**")
    st.write(f"💧 Humidity: **{humidity}**")
    st.write(f"🌬 Wind Speed: **{wind_speed}**")
    st.write(f"☁️ Cloud Cover: **{cloud_cover}**")
    st.write(f"🧪 Ozone: **{ozone}**")

# -----------------------------
# Model Input (ORDER MATTERS)
# -----------------------------
input_data = np.array([[
    latitude,
    temperature,
    humidity,
    wind_speed,
    cloud_cover,
    ozone
]])

# -----------------------------
# Prediction + Precautions
# -----------------------------
st.markdown("---")

if st.button("🔮 Predict UV Risk"):
    prediction = model.predict(input_data)
    risk = le.inverse_transform(prediction)[0]

    st.subheader("📊 Prediction Result")

    if risk == "Low":
        st.success("🟢 UV Risk: LOW")
        st.subheader("✅ Precautions")
        st.write("""
        • Normal outdoor activities are safe  
        • Wear sunglasses if outdoors for long time  
        • Stay hydrated
        """)

    elif risk == "Moderate":
        st.warning("🟡 UV Risk: MODERATE")
        st.subheader("⚠️ Precautions")
        st.write("""
        • Use sunscreen SPF 15+  
        • Wear hat or cap  
        • Avoid direct sun at noon
        """)

    else:
        st.error("🔴 UV Risk: HIGH")
        st.subheader("🚨 Precautions")
        st.write("""
        • Avoid sun exposure between **11 AM – 4 PM**  
        • Use **SPF 30+ sunscreen**  
        • Wear full-sleeve clothes, sunglasses & hat  
        • Stay indoors as much as possible
        """)

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.caption("UV Radiation Risk Prediction | ML Mini Project")
