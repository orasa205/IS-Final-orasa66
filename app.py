import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Intell Project", page_icon="🎓")

st.sidebar.title("📚 Navigation")
page = st.sidebar.radio("Go to", [
    "🏠 Home",
    "🤖 Ensemble Model (Iris)",
    "🧪 Test Ensemble Model",
    "🧠 Neural Network (Student)",
    "🧪 Test Neural Network"
])

if page == "🏠 Home":
    st.title("🎓 Intelligent Systems Project")
    st.markdown("---")
    st.markdown("""
    ## 📋 Project Overview
    
    This project demonstrates two machine learning models:
    
    ### 1. Ensemble Machine Learning Model (Iris Dataset)
    - **Type**: Classification
    - **Algorithm**: Voting Classifier (Random Forest + Gradient Boosting + SVM)
    - **Accuracy**: ~96.67%
    
    ### 2. Neural Network Model (Student Performance Dataset)
    - **Type**: Regression
    - **Architecture**: 3-layer MLP (64-32-16 neurons)
    - **MAE**: ~0.17
    
    ---
    
    ## 📊 Datasets Used
    
    | Dataset | Source | Purpose |
    |---------|--------|---------|
    | iris_dirty.csv | Kaggle | Flower classification |
    | std.csv | Kaggle | Student GPA prediction |
    
    ---
    
    ## 👨‍🎓 Project by: [Your Name]
    ## 📅 Date: 2026
    """)
    
elif page == "🤖 Ensemble Model (Iris)":
    st.title("🤖 Ensemble Machine Learning Model")
    st.markdown("---")
    
    st.markdown("""
    ## 📖 Model Description
    
    This page explains the Ensemble Model developed for Iris flower classification.
    
    ### 1. Data Preparation
    
    **Dataset Source**: Kaggle - Iris Dataset (Dirty version)
    
    **Original Dataset Issues**:
    - 8 missing values in Sepal.Length
    - 11 missing values in Sepal.Width
    - Inconsistent Species labels (Setosa, setosa, SETOSA, etc.)
    
    **Cleaning Steps**:
    1. Fill missing values with median
    2. Normalize Species labels to lowercase
    
    ### 2. Algorithm Theory
    
    **Ensemble Learning** combines multiple models to improve performance:
    
    - **Random Forest**: Bagging method with decision trees
    - **Gradient Boosting**: Sequential boosting method
    - **SVM (Support Vector Machine)**: Maximum margin classifier
    
    **Voting Classifier**: Uses soft voting (probability averaging)
    
    ### 3. Model Development Steps
    
    1. Load cleaned data
    2. Feature scaling (StandardScaler)
    3. Train-test split (80-20)
    4. Train ensemble model
    5. Evaluate with accuracy and classification report
    
    ### 4. Model Performance
    
    | Class | Precision | Recall | F1-Score |
    |-------|-----------|--------|----------|
    | Setosa | 1.00 | 1.00 | 1.00 |
    | Versicolor | 1.00 | 0.90 | 0.95 |
    | Virginica | 0.91 | 1.00 | 0.95 |
    | **Overall** | **0.97** | **0.97** | **0.97** |
    
    ### 5. References
    
    1. Iris Dataset: https://www.kaggle.com/datasets/uciml/iris
    2. Scikit-learn Documentation: https://scikit-learn.org/
    3. Ensemble Methods: Breiman, L. (1996)
    """)
    
elif page == "🧪 Test Ensemble Model":
    st.title("🧪 Test Ensemble Model")
    
    try:
        model = joblib.load('models/ensemble_model.pkl')
        scaler = joblib.load('models/iris_scaler.pkl')
        le = joblib.load('models/label_encoder.pkl')
        
        st.markdown("### 🌸 Enter Iris Flower Measurements")
        
        col1, col2 = st.columns(2)
        with col1:
            sepal_length = st.number_input("Sepal Length (cm)", 4.0, 8.0, 5.1)
            petal_length = st.number_input("Petal Length (cm)", 1.0, 7.0, 1.4)
        with col2:
            sepal_width = st.number_input("Sepal Width (cm)", 2.0, 5.0, 3.5)
            petal_width = st.number_input("Petal Width (cm)", 0.1, 3.0, 0.2)
        
        if st.button("🌺 Predict Species"):
            features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
            features_scaled = scaler.transform(features)
            prediction = model.predict(features_scaled)
            proba = model.predict_proba(features_scaled)[0]
            
            st.success(f"🌸 Predicted Species: **{le.inverse_transform(prediction)[0].upper()}**")
            
            st.markdown("#### Prediction Probabilities:")
            for cls, prob in zip(le.classes_, proba):
                st.progress(prob)
                st.write(f"  {cls.capitalize()}: {prob:.2%}")
                
    except Exception as e:
        st.error(f"Error loading model: {e}")
        
elif page == "🧠 Neural Network (Student)":
    st.title("🧠 Neural Network Model")
    st.markdown("---")
    
    st.markdown("""
    ## 📖 Model Description
    
    This page explains the Neural Network developed for Student GPA prediction.
    
    ### 1. Data Preparation
    
    **Dataset Source**: Kaggle - Student Performance Dataset
    
    **Original Dataset Issues**:
    - Inconsistent Yes/No values (yes, Yes, YES, No, no)
    - Missing values in some columns
    
    **Cleaning Steps**:
    1. Convert Yes/No to 1/0
    2. Convert categorical variables (Sex, Transportation) to numeric
    3. Handle outliers in Listening_in_Class
    
    ### 2. Algorithm Theory
    
    **Neural Network (MLP - Multi-Layer Perceptron)**:
    
    - **Input Layer**: 11 features
    - **Hidden Layer 1**: 64 neurons, ReLU activation
    - **Dropout**: 20%
    - **Hidden Layer 2**: 32 neurons, ReLU activation
    - **Dropout**: 20%
    - **Hidden Layer 3**: 16 neurons, ReLU activation
    - **Output Layer**: 1 neuron (linear activation for regression)
    
    **Optimizer**: Adam (learning rate = 0.001)
    **Loss Function**: Mean Squared Error (MSE)
    
    ### 3. Model Development Steps
    
    1. Load and preprocess data
    2. Feature scaling (StandardScaler)
    3. Train-test split (80-20)
    4. Build neural network architecture
    5. Train with early stopping
    6. Evaluate with MSE and MAE
    
    ### 4. Model Performance
    
    | Metric | Value |
    |--------|-------|
    | Test Loss (MSE) | 0.048 |
    | Test MAE | 0.174 |
    
    The model predicts GPA with average error of ~0.17 points.
    
    ### 5. References
    
    1. Student Performance Dataset: https://www.kaggle.com/datasets
    2. TensorFlow/Keras Documentation: https://keras.io/
    3. Deep Learning: Goodfellow, I., Bengio, Y., & Courville, A.
    """)

elif page == "🧪 Test Neural Network":
    st.title("🧪 Test Neural Network")
    
    try:
        from tensorflow.keras.models import load_model
        
        model = load_model('models/neural_network_model.keras')
        scaler = joblib.load('models/std_scaler.pkl')
        
        st.markdown("### 📊 Enter Student Information")
        
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Student Age", 18, 30, 20)
            sex = st.selectbox("Sex", ["Male", "Female"])
            additional_work = st.selectbox("Additional Work", ["No", "Yes"])
            sports = st.selectbox("Sports Activity", ["No", "Yes"])
            transport = st.selectbox("Transportation", ["Bus", "Private"])
            study_hours = st.slider("Weekly Study Hours", 0, 25, 10)
            
        with col2:
            reading = st.selectbox("Reading", ["No", "Yes"])
            notes = st.selectbox("Notes", ["No", "Yes"])
            listening = st.selectbox("Listening in Class", ["No", "Yes"])
            project = st.selectbox("Project Work", ["No", "Yes"])
            attendance = st.slider("Attendance %", 0, 100, 80)
        
        if st.button("📈 Predict GPA"):
            sex_val = 0 if sex == "Male" else 1
            additional_val = 1 if additional_work == "Yes" else 0
            sports_val = 1 if sports == "Yes" else 0
            transport_val = 1 if transport == "Private" else 0
            reading_val = 1 if reading == "Yes" else 0
            notes_val = 1 if notes == "Yes" else 0
            listening_val = 1 if listening == "Yes" else 0
            project_val = 1 if project == "Yes" else 0
            
            features = np.array([[age, sex_val, additional_val, sports_val, transport_val,
                                 study_hours, reading_val, notes_val, listening_val, 
                                 project_val, attendance]])
            features_scaled = scaler.transform(features)
            
            prediction = model.predict(features_scaled)[0][0]
            prediction = max(0, min(4, prediction))
            
            st.success(f"📊 Predicted GPA: **{prediction:.2f}** / 4.0")
            
            if prediction >= 3.5:
                st.balloons()
                st.markdown("🌟 Excellent Performance!")
            elif prediction >= 3.0:
                st.markdown("👍 Good Performance!")
            elif prediction >= 2.0:
                st.markdown("📚 Average Performance")
            else:
                st.markdown("⚠️ Needs Improvement")
                
    except Exception as e:
        st.error(f"Error loading model: {e}")
