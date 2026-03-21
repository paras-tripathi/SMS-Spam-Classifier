# app.py — Email Spam Classifier Web App
import streamlit as st
import pickle
import pandas as pd

# App title
st.title("📧 Email Spam Classifier")
st.write("Enter an email below to check if it is Spam or Ham!")

# Load model and feature columns
with open('src/spam_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('src/feature_columns.pkl', 'rb') as f:
    feature_columns = pickle.load(f)
    
# Prediction function
def predict_email(email_text):
    word_counts = {}
    for word in email_text.lower().split():
        if word in feature_columns:
            word_counts[word] = word_counts.get(word, 0) + 1
    input_df = pd.DataFrame([word_counts], columns=feature_columns).fillna(0)
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0]
    return prediction, probability

# Text input box
email_input = st.text_area("✉️ Paste your email here:", height=200)

# Button
if st.button("🔍 Check Email"):
    if email_input.strip() == "":
        st.warning("Please enter some email text!")
    else:
        prediction, probability = predict_email(email_input)
        confidence = probability[prediction] * 100

        if prediction == 1:
            st.error(f"🚨 SPAM detected! Confidence: {confidence:.1f}%")
        else:
            st.success(f"✅ This is HAM (Not Spam)! Confidence: {confidence:.1f}%")    