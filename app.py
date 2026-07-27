import streamlit as st
import pdfplumber  # ya pypdf jo bhi aap use kar rahi hain

# Page configuration
st.set_page_config(page_title="AI Resume Screener", page_icon="📝")

# Header Section (Ye top par dikhega)
st.markdown("### Created by **Shreya** | [GitHub](https://github.com/Shreyyyyaa) | [LinkedIn](https://linkedin.com/in/YOUR_LINKEDIN_USERNAME)")
st.write("---")
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# Streamlit Page Config
st.set_page_config(page_title="AI Resume Screener", layout="wide")

st.title("AI Resume Screener & Candidate Matcher")
st.write("Job Description aur Resume upload karke instant Match Score nikalein!")

# Text cleaning function
def clean_text(text):
    text = re.sub(r'http\S+\s*', ' ', text)
    text = re.sub(r'#\S+', '', text)
    text = re.sub(r'@\S+', '  ', text)
    text = re.sub(r'[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', text)
    text = re.sub(r'[^\x00-\x7f]', r' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.lower().strip()

# PDF Text Extractor
def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + " "
    return text

# UI Layout
col1, col2 = st.columns(2)

with col1:
    jd_text = st.text_area("Job Description (JD) Paste Karein:", height=250)

with col2:
    uploaded_file = st.file_uploader("Candidate Resume Upload Karein (PDF)", type=["pdf"])

# Analyze Button
if st.button("Analyze Resume", type="primary"):
    if not jd_text or not uploaded_file:
        st.error("Kripya Job Description aur Resume PDF dono provide karein!")
    else:
        with st.spinner("Analyzing match score..."):
            # 1. Resume text extract karein
            resume_text = extract_pdf_text(uploaded_file)
            
            # 2. Clean both texts
            cleaned_jd = clean_text(jd_text)
            cleaned_resume = clean_text(resume_text)
            
            # 3. TF-IDF Match Score calculation
            vectorizer = TfidfVectorizer()
            tfidf_matrix = vectorizer.fit_transform([cleaned_jd, cleaned_resume])
            match_percentage = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0] * 100
            
            # 4. Display Results
            st.success("Analysis Complete!")
            st.metric(label="Resume Match Score", value=f"{match_percentage:.2f}%")
            
            if match_percentage >= 70:
                st.balloons()
                st.write("🎉 **Great Match!** Candidate fits the Job Description well.")
            elif match_percentage >= 40:
                st.write("⚡ **Moderate Match!** Candidate has some required skills.")
            else:
                st.write("❌ **Low Match.** Candidate skills do not match the Job Description adequately.")
                # Footer Section (Ye app ke sabse neeche dikhega)
st.write("---")
st.markdown("💻 Built with **Python & Streamlit** | Connect with me on [GitHub](https://github.com/Shreyyyyaa) | [LinkedIn](https://linkedin.com/in/YOUR_LINKEDIN_USERNAME)")
