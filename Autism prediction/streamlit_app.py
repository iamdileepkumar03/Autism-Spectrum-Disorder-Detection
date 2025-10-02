import streamlit as st
import pickle
import pandas as pd
import numpy as np
import os

# Set page configuration
st.set_page_config(
    page_title="Autism Spectrum Disorder Prediction",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
        padding: 20px;
    }
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    h1 {
        color: #0d6efd;
        margin-bottom: 30px;
    }
    .stButton>button {
        width: 100%;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

# Load the model and encoders
@st.cache_resource
def load_model_and_encoders():
    model_path = os.path.join(os.path.dirname(__file__), 'Autism Prediction', 'best_model.pkl')
    encoders_path = os.path.join(os.path.dirname(__file__), 'Autism Prediction', 'encoders.pkl')
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(encoders_path, 'rb') as f:
        encoders = pickle.load(f)
    
    return model, encoders

model, encoders = load_model_and_encoders()

# Main app
st.title("Autism Spectrum Disorder Prediction")

# Create form
with st.form("autism_prediction_form"):
    st.subheader("Behavioral Characteristics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        A1_Score = st.selectbox(
            "A1: Does the child look at you when you call his/her name?",
            options=["", "No", "Yes"],
            index=0,
            key="A1"
        )
        
        A3_Score = st.selectbox(
            "A3: Does the child point to indicate that he/she wants something?",
            options=["", "No", "Yes"],
            index=0,
            key="A3"
        )
        
        A5_Score = st.selectbox(
            "A5: Does the child pretend?",
            options=["", "No", "Yes"],
            index=0,
            key="A5"
        )
        
        A7_Score = st.selectbox(
            "A7: If someone is upset, does the child show signs of wanting to comfort them?",
            options=["", "No", "Yes"],
            index=0,
            key="A7"
        )
        
        A9_Score = st.selectbox(
            "A9: Does the child use simple gestures?",
            options=["", "No", "Yes"],
            index=0,
            key="A9"
        )
    
    with col2:
        A2_Score = st.selectbox(
            "A2: How easy is it for you to get eye contact with the child?",
            options=["", "No", "Yes"],
            index=0,
            key="A2"
        )
        
        A4_Score = st.selectbox(
            "A4: Does the child point to share interest with you?",
            options=["", "No", "Yes"],
            index=0,
            key="A4"
        )
        
        A6_Score = st.selectbox(
            "A6: Does the child follow where you're looking?",
            options=["", "No", "Yes"],
            index=0,
            key="A6"
        )
        
        A8_Score = st.selectbox(
            "A8: Would you describe the child's first words as typical?",
            options=["", "No", "Yes"],
            index=0,
            key="A8"
        )
        
        A10_Score = st.selectbox(
            "A10: Does the child stare at nothing with no apparent purpose?",
            options=["", "No", "Yes"],
            index=0,
            key="A10"
        )
    
    st.subheader("Personal Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Age (in years)", min_value=1, max_value=100, step=1)
        
        ethnicity = st.selectbox(
            "Ethnicity",
            options=["", "White", "Hispanic", "Black", "Asian", "Other"],
            index=0
        )
        
        austim = st.selectbox(
            "Does the child have autism?",
            options=["", "No", "Yes"],
            index=0
        )
        
        used_app_before = st.selectbox(
            "Used App Before",
            options=["", "No", "Yes"],
            index=0
        )
    
    with col2:
        gender = st.selectbox(
            "Gender",
            options=["", "Male", "Female"],
            index=0
        )
        
        jaundice = st.selectbox(
            "Born with jaundice",
            options=["", "No", "Yes"],
            index=0
        )
        
        contry_of_res = st.text_input("Country of Residence")
        
        relation = st.selectbox(
            "Relation to Child",
            options=["", "Parent", "Self", "Caregiver", "Medical Staff", "Relative", "Other"],
            index=0
        )
    
    result = st.number_input("Score", min_value=0, max_value=30, step=1)
    
    submit_button = st.form_submit_button(label="Predict")

# Process form submission
if submit_button:
    # Validate inputs
    if not all([A1_Score, A2_Score, A3_Score, A4_Score, A5_Score, 
                A6_Score, A7_Score, A8_Score, A9_Score, A10_Score, 
                age, gender, ethnicity, jaundice, austim, 
                contry_of_res, used_app_before, relation]):
        st.error("Please fill in all fields")
    else:
        # Convert Yes/No to 1/0
        binary_mapping = {"Yes": 1, "No": 0}
        gender_mapping = {"Male": "m", "Female": "f"}
        
        # Create input data dictionary
        data = {
            'A1_Score': binary_mapping[A1_Score],
            'A2_Score': binary_mapping[A2_Score],
            'A3_Score': binary_mapping[A3_Score],
            'A4_Score': binary_mapping[A4_Score],
            'A5_Score': binary_mapping[A5_Score],
            'A6_Score': binary_mapping[A6_Score],
            'A7_Score': binary_mapping[A7_Score],
            'A8_Score': binary_mapping[A8_Score],
            'A9_Score': binary_mapping[A9_Score],
            'A10_Score': binary_mapping[A10_Score],
            'age': age,
            'gender': gender_mapping[gender],
            'ethnicity': ethnicity,
            'jaundice': binary_mapping[jaundice],
            'austim': binary_mapping[austim],
            'contry_of_res': contry_of_res,
            'used_app_before': binary_mapping[used_app_before],
            'result': result,
            'relation': relation
        }
        
        # Create DataFrame from input data
        input_df = pd.DataFrame([data])
        
        # Convert numeric features to appropriate types
        numeric_features = ['A1_Score', 'A2_Score', 'A3_Score', 'A4_Score', 'A5_Score', 
                           'A6_Score', 'A7_Score', 'A8_Score', 'A9_Score', 'A10_Score', 
                           'age', 'result']
        
        for feature in numeric_features:
            if feature in input_df.columns:
                input_df[feature] = pd.to_numeric(input_df[feature])
        
        # Preprocess the input data using the encoders
        for column in input_df.columns:
            if column in encoders:
                input_df[column] = encoders[column].transform(input_df[column].values.reshape(-1, 1))
        
        # Make prediction
        prediction = model.predict(input_df)
        probability = model.predict_proba(input_df)
        
        # Display results
        st.markdown("---")
        st.subheader("Prediction Result")
        
        if prediction[0] == 1:
            st.error(f"Autism Spectrum Disorder detected with {probability[0][1]*100:.2f}% probability")
        else:
            st.success(f"No Autism Spectrum Disorder detected (Probability: {probability[0][1]*100:.2f}%)")
        
        st.markdown("""
        <div style="background-color: #f8f9fa; padding: 15px; border-radius: 5px; margin-top: 20px;">
            <p><strong>Disclaimer:</strong> This prediction is based on a machine learning model and should not be used as a substitute for professional medical diagnosis. Please consult with a healthcare professional for proper diagnosis and treatment.</p>
        </div>
        """, unsafe_allow_html=True)

# Add information about the app
with st.expander("About this app"):
    st.write("""
    This application uses machine learning to predict the likelihood of Autism Spectrum Disorder based on behavioral and personal characteristics.
    The model was trained on the Autism Screening Adult Data Set from the UCI Machine Learning Repository.
    """)