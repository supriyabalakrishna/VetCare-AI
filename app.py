# =========================================
# 🐾 VETERINARY AI CHATBOT (FINAL STABLE VERSION)
# =========================================

import streamlit as st
import pandas as pd
import time
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ================= PAGE =================
st.set_page_config(page_title="VetCare AI ", layout="wide")

# ================= THEME =================
theme = st.sidebar.selectbox("🌗 Theme", ["Dark ", "Light "])

if theme == "Dark ":
    bg_color = "#0E1117"
    text_color = "white"
else:
    bg_color = "#FFF8F0"
    text_color = "#000000"

# ================= CSS =================
st.markdown(f"""
<style>
[data-testid="stAppViewContainer"] {{
    background-color: {bg_color};
}}

[data-testid="stSidebar"] {{
    background-color: {bg_color};
}}

h1, h2, h3, h4, p, label {{
    color: {text_color} !important;
}}

.stButton > button {{
    background-color: #FF6F61;
    color: white;
    border-radius: 10px;
}}
</style>
""", unsafe_allow_html=True)

# ================= TITLE =================
st.markdown("## 🐾 VetCare AI Assistant")
st.caption("AI-powered veterinary symptom checker for pet health insights")

# ================= MODEL =================
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
    return tokenizer, model

tokenizer, model = load_model()

# ================= DATA =================
@st.cache_data
def load_data():
    df = pd.read_csv("pet-health-symptoms-dataset.csv")

    if "text" not in df.columns:
        df["text"] = df.iloc[:, 0]

    if "condition" not in df.columns:
        df["condition"] = df.iloc[:, -1]

    return df

df = load_data()

# ================= VECTOR =================
@st.cache_resource
def build_vectorizer(texts):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(texts)
    return vectorizer, vectors

vectorizer, vectors = build_vectorizer(df["text"])

# ================= EMERGENCY =================
def check_emergency(text):
    keywords = ["seizure", "collapsed", "not breathing", "bleeding"]
    return any(k in text.lower() for k in keywords)

# ================= RULE ENGINE =================
def rule_engine(text):
    t = text.lower()

    # Skin
    if "itch" in t or "scratching" in t or "dry skin" in t:
        return ("Allergic dermatitis / Flea allergy", "Low")

    # Gastro
    if "vomit" in t and "not eating" in t:
        return ("Gastroenteritis", "Medium")

    # Fever
    if "fever" in t and "weak" in t:
        return ("Possible infection", "Medium")

    # Behavioral + appetite
    if ("not eating" in t and "hiding" in t) or ("not eating" in t and "weak" in t):
        return ("Stress, infection, or underlying illness", "Medium")

    if "strange" in t or "not active" in t:
        return ("Behavioral issue / mild discomfort", "Low")

    return None

# ================= SIMILARITY =================
def similarity_engine(text):
    vec = vectorizer.transform([text])
    sim = cosine_similarity(vec, vectors).flatten()
    idx = sim.argmax()
    return df.iloc[idx]["condition"], sim[idx]

# ================= LLM =================
def llm_engine(text, pet):
    prompt = f"""
You are a veterinarian.

Pet: {pet}
Symptoms: {text}

Provide:

Disease:
Urgency:
Advice:
Visit Vet:
Confidence:
"""

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)
    outputs = model.generate(**inputs, max_new_tokens=200)

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # fallback if bad output
    if "Disease" not in response or "You are" in response:
        return """ Disease: Possible general illness or stress

 Urgency: Medium

 Advice:
- Monitor symptoms
- Ensure hydration
- Provide rest

 Visit Vet:
If symptoms persist beyond 24 hours

 Confidence: Low
"""

    return response

# ================= RESPONSE =================
def get_response(user_input, pet_type):

    # Emergency
    if check_emergency(user_input):
        return """🚨 EMERGENCY ALERT

Immediate veterinary care required!

 Confidence: HIGH
"""

    # Rule
    rule = rule_engine(user_input)
    if rule:
        disease, urgency = rule
        return f"""
 Disease: {disease}

 Urgency: {urgency}

 Advice:
- Monitor condition
- Ensure hydration
- Provide proper rest

 Visit Vet:
If symptoms worsen or persist

 Confidence: High
"""

    # Similarity
    disease, score = similarity_engine(user_input)

    if score > 0.4:
        confidence = "High" if score > 0.7 else "Medium"

        return f"""
 Disease: {disease}

 Urgency: Medium

 Advice:
- Monitor symptoms
- Maintain hygiene
- Provide balanced diet

 Visit Vet:
If symptoms persist

 Confidence: {confidence}
"""

    # LLM fallback
    return llm_engine(user_input, pet_type)

# ================= UI =================

pet_type = st.selectbox(" Pet Type", ["Dog", "Cat", "Other"])
user_input = st.text_input("Describe symptoms...")

if st.button("Analyze"):

    with st.spinner("🐾 Analyzing..."):
        time.sleep(1)

    if user_input:
        response = get_response(user_input, pet_type)

        st.markdown(response)

st.markdown("---")
st.caption(" Caring for animals isn’t what I do, it's who I am")