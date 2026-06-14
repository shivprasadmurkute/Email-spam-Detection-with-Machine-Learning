import streamlit as st
import joblib
import os

# Set up page layout and appearance
st.set_page_config(
    page_title="SMS & Email Spam Guard AI",
    page_icon="🛡️",
    layout="centered"
)

st.title("🛡️ SMS & Email Spam Detector")
st.write("""
Identify untrustworthy, phishing, or advertising messages instantly. 
This web app uses a Naive Bayes NLP model to analyze text signatures.
""")

MODEL_PATH = 'spam_model.joblib'

# Check if model file exists
if not os.path.exists(MODEL_PATH):
    st.error(f"⚠️ Model file `{MODEL_PATH}` not found! Please run your Jupyter Notebook first to train and save the pipeline.")
else:
    # Load the pre-trained pipeline (includes Vectorizer + Model)
    pipeline = joblib.load(MODEL_PATH)
    
    st.subheader("Message Scanner")
    user_input = st.text_area(
        "Paste or type the message text below:", 
        placeholder="e.g., Free entry in 2 a wkly comp to win FA Cup final tkts! Text FA to 87121...",
        height=150
    )
    
    if st.button("Analyze Message"):
        if user_input.strip() == "":
            st.warning("Please type or paste a message first before testing.")
        else:
            # Make a prediction
            prediction = pipeline.predict([user_input])[0]
            probabilities = pipeline.predict_proba([user_input])[0]
            
            # Map probabilities to classes
            class_labels = pipeline.classes_
            prob_dict = dict(zip(class_labels, probabilities))
            
            st.write("---")
            if prediction == 'spam':
                st.error(f"🚨 **Warning: This looks like SPAM!**")
                st.metric(label="Spam Confidence Score", value=f"{prob_dict['spam'] * 100:.2f}%")
            else:
                st.success(f"✅ **Safe: This looks like HAM (Legitimate).**")
                st.metric(label="Safe/Ham Confidence Score", value=f"{prob_dict['ham'] * 100:.2f}%")
                
            # Extra structural visual breakdown
            st.progress(float(prob_dict['spam']))
            st.caption("Visualizer: Fill status towards the right indicates a higher risk profile.")