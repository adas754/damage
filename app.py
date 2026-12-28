
import streamlit as st
import pandas as pd
import pickle

# Page settings
st.set_page_config(
    page_title="Waterproofing Damage Prediction",
    page_icon="🏠",
    layout="wide"
)

# Load saved model
with open("logistic_regression_model_damage.pkl", "rb") as file:
    model = pickle.load(file)

# Load preprocessing
with open("preprocessing_damage.pkl", "rb") as file:
    preprocessing = pickle.load(file)

scaler = preprocessing["scaler"]
encoder = preprocessing["encoder"]
feature_columns = preprocessing["columns"]

lower_limits = preprocessing["lower_limits"]
upper_limits = preprocessing["upper_limits"]

# Website title
st.title("Waterproofing Damage Prediction System")

st.write("Enter material properties to predict waterproofing damage level.")

# Input section
st.header("Material Information")

col1, col2 = st.columns(2)

with col1:

    material = st.selectbox(
        "Material Type",
        ["Concrete", "Mortar", "Wood", "Steel"]
    )

    coating = st.selectbox(
        "Coating Type",
        ["Nano-TiO2", "Nano-Silica", "Uncoated"]
    )

    thickness = st.number_input(
        "Coating Thickness (um)",
        min_value=0.0,
        value=25.0
    )

    water_absorption = st.number_input(
        "Water Absorption (%)",
        min_value=0.0,
        value=3.5
    )

    contact_angle = st.number_input(
        "Contact Angle (degree)",
        min_value=0.0,
        value=110.0
    )

    permeability = st.number_input(
        "Water Permeability Index",
        min_value=0.0,
        value=1.2
    )

with col2:

    moisture = st.number_input(
        "Moisture Content (%)",
        min_value=0.0,
        value=2.5
    )

    crack_width = st.number_input(
        "Crack Width (mm)",
        min_value=0.0,
        value=0.05
    )

    exposure = st.number_input(
        "Exposure Time (hours)",
        min_value=0.0,
        value=48.0
    )

    strength = st.number_input(
        "Compressive Strength (MPa)",
        min_value=0.0,
        value=35.0
    )

    effectiveness = st.number_input(
        "Waterproof Effectiveness (%)",
        min_value=0.0,
        max_value=100.0,
        value=85.0
    )

# Prediction button
if st.button("Predict Damage Level", type="primary"):

    # Collect input values
    input_data = {
        "Material_Type": material,
        "Coating_Type": coating,
        "Coating_Thickness_um": thickness,
        "Water_Absorption_pct": water_absorption,
        "Contact_Angle_deg": contact_angle,
        "Water_Permeability_index": permeability,
        "Moisture_Content_pct": moisture,
        "Crack_Width_mm": crack_width,
        "Exposure_Time_hours": exposure,
        "Compressive_Strength_MPa": strength,
        "Waterproof_Effectiveness_pct": effectiveness
    }

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    # Apply encoding
    input_df = pd.get_dummies(
        input_df,
        drop_first=True,
        dtype=int
    )

    # Match training columns
    input_df = input_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Apply outlier handling
    for col in lower_limits:
        input_df[col] = input_df[col].clip(
            lower_limits[col],
            upper_limits[col]
        )

    # Apply scaling
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)

    predicted_label = encoder.inverse_transform(prediction)[0]

    # Prediction probability
    probabilities = model.predict_proba(input_scaled)[0]

    st.divider()

    st.subheader("Prediction Result")

    st.success(f"Predicted Damage Level: {predicted_label}")

    st.subheader("Prediction Probabilities")

    probability_df = pd.DataFrame({
        "Damage Level": encoder.classes_,
        "Probability (%)": probabilities * 100
    })

    st.bar_chart(
        probability_df.set_index("Damage Level")
    )

    st.dataframe(
        probability_df,
        use_container_width=True
    )
