import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

df = pd.read_csv("reports.csv")
model = make_pipeline(TfidfVectorizer(), LogisticRegression())
model.fit(df["report"], df["urgency"])

danger = ["bleeding", "unconscious", "breathe", "breathing",
          "cut open", "insides", "cannot walk", "cannot move",
          "cannot stand", "beat", "hit by", "burned", "broke", "drain"]

def urgency(text):
    if any(word in text.lower() for word in danger):
        return "High"
    return model.predict([text])[0]

st.title("Street Animal Emergency Fund (Demo)")
report = st.text_area("What did you see? (in English)")

if report.strip():
    st.subheader("Urgency: " + urgency(report))
    st.caption("This is an estimate. If in doubt, call a vet now.")

    if "raised" not in st.session_state:
        st.session_state.raised = 0
    if st.button("Donate 50 BDT (demo, no real money)"):
        st.session_state.raised += 50
    st.progress(min(st.session_state.raised / 500, 1.0))
    st.write("Raised:", st.session_state.raised, "of 500 BDT")
