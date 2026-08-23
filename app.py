import streamlit as st
import pandas as pd
import joblib

model = joblib.load("logistic_model.pkl")

st.title("Titanic Survival Prediction")
st.write("Enter passenger details to predict survival.")

pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["female", "male"])
age = st.number_input("Age", min_value=0.0, max_value=100.0, value=25.0)
sibsp = st.number_input("Siblings/Spouses Aboard", min_value=0, max_value=10, value=0)
parch = st.number_input("Parents/Children Aboard", min_value=0, max_value=10, value=0)
fare = st.number_input("Fare", min_value=0.0, value=32.0)
embarked = st.selectbox("Port of Embarkation", ["C", "Q", "S"])

if st.button("Predict"):

    sex_male = 1 if sex == "male" else 0
    embarked_Q = 1 if embarked == "Q" else 0
    embarked_S = 1 if embarked == "S" else 0

    input_data = pd.DataFrame({
        "PassengerId": [1],
        "Pclass": [pclass],
        "Age": [age],
        "SibSp": [sibsp],
        "Parch": [parch],
        "Fare": [fare],
        "Sex_male": [sex_male],
        "Embarked_Q": [embarked_Q],
        "Embarked_S": [embarked_S]
    })

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.success("Prediction: Passenger is likely to SURVIVE.")
    else:
        st.error("Prediction: Passenger is likely to NOT SURVIVE.")