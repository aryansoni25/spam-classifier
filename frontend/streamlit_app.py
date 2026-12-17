import streamlit as st
import requests
import os

# Page configuration
st.set_page_config(
    page_title="SMS Spam Classifier",
    page_icon="📩",
    layout="centered"
)

API_URL = os.getenv(
    "API_URL",
    "http://localhost:8000/predict"
)

# Custom CSS
st.markdown("""
<style>
.main {
    background-color: #f8fafc;
}
.title {
    text-align: center;
    font-size: 40px;
    font-weight: bold;
    color: #2563eb;
}
.subtitle {
    text-align: center;
    color: #64748b;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown(
    '<div class="title">📩 SMS Spam Classifier</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-powered SMS Spam Detection System</div>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("Analyze Your Message")

# Input
message = st.text_area(
    "Enter your SMS message",
    placeholder="Example: Congratulations! You have won a free prize...",
    height=150,
    max_chars=10000
)

# Example messages
st.write("Try an example:")

col1, col2 = st.columns(2)

with col1:
    if st.button("📩 Spam Example"):
        st.session_state.message = (
            "Congratulations! You have won a free prize. "
            "Click now to claim your reward!"
        )

with col2:
    if st.button("💬 Normal Example"):
        st.session_state.message = (
            "Hey, are we meeting tomorrow for the project?"
        )

if "message" in st.session_state:
    message = st.session_state.message

# Prediction
if st.button("🔍 Check Message", use_container_width=True):

    if not message.strip():
        st.warning("Please enter a message first.")

    else:
        try:
            with st.spinner("Analyzing your message..."):

                response = requests.post(
                    API_URL,
                    json={"text": message},
                    timeout=15
                )

            if response.status_code == 200:

                result = response.json()

                prediction = result["prediction"]
                probability = result["spam_probability"]
                is_spam = result["is_spam"]

                st.divider()
                st.subheader("Analysis Result")

                if is_spam:
                    st.error("🚨 SPAM MESSAGE DETECTED")
                else:
                    st.success("✅ THIS IS A LEGITIMATE MESSAGE")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Prediction",
                        prediction.replace("_", " ").upper()
                    )

                with col2:
                    st.metric(
                        "Spam Probability",
                        f"{probability * 100:.2f}%"
                    )

                st.progress(float(probability))

                st.caption(
                    "Spam probability represents the model's estimated "
                    "probability that the message belongs to the spam class."
                )

            else:
                st.error(f"API Error: {response.status_code}")
                st.write(response.text)

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to FastAPI. "
                "Make sure your backend is running on port 8000."
            )

        except requests.exceptions.Timeout:
            st.error("The API request timed out.")

        except requests.exceptions.RequestException as e:
            st.error(f"Request failed: {e}")

st.divider()

st.markdown(
    "<center>Built with Python, Streamlit, FastAPI and Machine Learning</center>",
    unsafe_allow_html=True
)
