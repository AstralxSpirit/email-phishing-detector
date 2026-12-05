
import streamlit as st
import tensorflow as tf
import json

# Page configuration
st.set_page_config(
    page_title="Email Phishing Detector",
    page_icon="📧",
    layout="centered"
)

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "model/email_detector_tensorflow.keras",
        compile=False
    )

# Load vocabulary and reconstruct vectorizer
@st.cache_resource
def load_vectorizer():
    with open("model/email_vocabulary.json", "r") as file:
        vocabulary = json.load(file)

    vectorizer = tf.keras.layers.TextVectorization(
        max_tokens=20000,
        output_mode="int",
        output_sequence_length=300
    )

    vectorizer.set_vocabulary(vocabulary)
    return vectorizer


model = load_model()
vectorizer = load_vectorizer()

# Interface
st.title("📧 Email Phishing Detector")
st.write("AI-powered email classification using TensorFlow.")

subject = st.text_input("Email Subject")

email_body = st.text_area(
    "Email Content",
    height=220,
    placeholder="Paste your email content here..."
)

if st.button("Analyze Email", type="primary"):

    if not email_body.strip():
        st.warning("Please enter email content.")
    else:
        email_text = (
            "Subject: " + subject
            + " Email: " + email_body
        )

        processed_email = vectorizer([email_text])

        prediction = model.predict(
            processed_email,
            verbose=0
        )[0][0]

        st.divider()

        if prediction >= 0.5:
            st.error("⚠️ Phishing / Spam Detected")
            confidence = prediction * 100
        else:
            st.success("✅ Legitimate Email")
            confidence = (1 - prediction) * 100

        st.metric(
            "Model prediction score",
            f"{confidence:.2f}%"
        )

        st.caption(
            "This score represents the model's confidence "
            "in its predicted class, not a guarantee of safety."
        )
