from pathlib import Path
import joblib
import streamlit as st

st.set_page_config(page_title="Spam Message Detector", page_icon="📩")


@st.cache_resource
def load_detector():
    model_path = Path(__file__).resolve().parent / "spam_detector.pkl"
    saved_data = joblib.load(model_path)
    return saved_data["model"], saved_data["vectorizer"]


model, vectorizer = load_detector()

st.title("SMS Spam Detector")
st.write(
    "Enter an SMS message below to check whether it looks like spam or a legitimate message."
)

message = st.text_area(
    "SMS Message",
    placeholder="Type or paste an SMS message here...",
    height=150,
)

if st.button("Predict"):
    if message.strip():
        message_tfidf = vectorizer.transform([message])
        prediction = model.predict(message_tfidf)[0]
        if prediction == "spam":
            st.warning("Spam Warning: This message is classified as SPAM.")
        else:
            st.success("Not Spam: This message is classified as legitimate (ham).")
    else:
        st.warning("Please enter an SMS message first.")
