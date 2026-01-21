import streamlit as st
from transformers import pipeline
import time

# -----------------------------
# Load hate speech model
# -----------------------------
@st.cache_resource
def load_model():
    return pipeline(
        "text-classification",
        model="unitary/toxic-bert",
        return_all_scores=True
    )

classifier = load_model()

# -----------------------------
# Helper functions
# -----------------------------
def detect_hate(text):
    results = classifier(text)[0]
    for r in results:
        if r["label"] in ["toxic", "severe_toxic", "hate"] and r["score"] > 0.7:
            return True, r["label"], r["score"]
    return False, None, None


def explain(label):
    explanations = {
        "toxic": "The message contains aggressive or disrespectful language.",
        "severe_toxic": "The message promotes extreme hostility which can be harmful.",
        "hate": "The message targets a group in a discriminatory or hateful way."
    }
    return explanations.get(label, "This content violates community guidelines.")


def suggest_rephrase():
    return "Try expressing your opinion in a respectful and non-offensive manner."


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Hate Speech Barrier", page_icon="🛑")

st.title("🛑 Social Media Hate Speech Barrier")
st.write("This system checks messages before upload to prevent hate speech.")

if "uploaded_messages" not in st.session_state:
    st.session_state.uploaded_messages = []

user_text = st.text_area("Enter your message to upload:")

if st.button("Upload Message"):
    if user_text.strip() == "":
        st.warning("Please enter a message.")
    else:
        with st.spinner("Analyzing and understanding context..."):
            time.sleep(2)
            is_hate, label, score = detect_hate(user_text)

        if is_hate:
            st.error("❌ Upload Blocked")
            st.write("**Reason:**", explain(label))
            st.write("**Suggested Rephrase:**", suggest_rephrase())
        else:
            st.success("✅ Message uploaded successfully!")
            st.session_state.uploaded_messages.append(user_text)

st.divider()

st.subheader("📤 Uploaded Messages")
if st.session_state.uploaded_messages:
    for i, msg in enumerate(st.session_state.uploaded_messages, 1):
        st.write(f"{i}. {msg}")
else:
    st.write("No messages uploaded yet.")
