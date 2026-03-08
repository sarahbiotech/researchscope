import streamlit as st
import PyPDF2
from transformers import AutoTokenizer, AutoModel
import torch
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd

st.set_page_config(page_title="SciBERT Paper Analyzer", layout="wide")
st.title("SciBERT Research Paper Analyzer")

uploaded_file = st.file_uploader("Upload your research paper (PDF)", type=["pdf"])

if uploaded_file:
    # قراءة PDF
    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    
    st.write(f"PDF loaded successfully. Total characters: {len(text)}")

    # تقسيم النص إلى جمل
    sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 20]
    st.write(f"Total sentences detected: {len(sentences)}")

    if sentences:
        st.info("Extracting embeddings using SciBERT...")

        # تحميل SciBERT
        tokenizer = AutoTokenizer.from_pretrained("allenai/scibert_scivocab_uncased")
        model = AutoModel.from_pretrained("allenai/scibert_scivocab_uncased")

        # تحويل الجمل إلى embeddings
        inputs = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
        
        embeddings = outputs.last_hidden_state.mean(dim=1).numpy()

        # حساب التشابه بين الجمل لاستخراج أهم الجمل
        sim_matrix = cosine_similarity(embeddings)
        scores = sim_matrix.sum(axis=1)
        ranked_indices = np.argsort(scores)[::-1]
        top_sentences = [sentences[i] for i in ranked_indices[:10]]

        st.subheader("Top 10 Key Sentences Based on SciBERT Embeddings")
        for s in top_sentences:
            st.write("-", s)

        # CSV للتحميل
        df = pd.DataFrame({"Key Sentences": top_sentences})
        df.to_csv("key_sentences.csv", index=False)
        st.download_button(
            label="Download Key Sentences as CSV",
            data=open("key_sentences.csv", "rb"),
            file_name="key_sentences.csv",
            mime="text/csv"
        )