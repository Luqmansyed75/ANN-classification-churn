import streamlit as st
import numpy as np
import tensorflow as tf
import pandas as pd
import pickle 

#load the trained model
model=tf.keras.models.load_model('model.h5')

# Load the scaler
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f) 

# Load the label encoder for gender
with open('label_encoder_gender.pkl', 'rb') as f:
    label_encoder_gender = pickle.load(f) 

# Load the one-hot encoder
with open('one_hot_encoder.pkl', 'rb') as f:
    ohe = pickle.load(f)

# stream lit app
st.title("Customer Churn Prediction")

# User input
geography = st.selectbox('Geography', ohe.categories_[0])
gender = st.selectbox('Gender', label_encoder_gender.classes_)
age = st.slider('Age', 18, 92)
balance = st.number_input('Balance')
credit_score = st.number_input('Credit Score')
estimated_salary = st.number_input('Estimated Salary')
tenure = st.slider('Tenure', 0, 10)
num_of_products = st.slider('Number of Products', 1, 4)
has_cr_card = st.selectbox('Has Credit Card', [0, 1])
is_active_member = st.selectbox('Is Active Member', [0, 1])

# Prepare the input data
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_of_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

#one hot encoded geography
geo_encoded = ohe.transform([[geography]]).toarray()
geo_df = pd.DataFrame(geo_encoded, columns=ohe.get_feature_names_out(['Geography']))

# Combine all input data
input_data = pd.concat([input_data.reset_index(drop=True), geo_df], axis=1)     
input_data=scaler.transform(input_data)
#predict churn
prediction = model.predict(input_data)
churn_prob = prediction[0][0]  
# Display the result
if churn_prob > 0.5:
    st.write(f"The customer is likely to churn with a probability of {churn_prob:.2f}")
else:
    st.write(f"The customer is unlikely to churn with a probability of {churn_prob:.2f}")


