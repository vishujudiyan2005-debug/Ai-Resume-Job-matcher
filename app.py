import fitz  # PyMuPDF
import streamlit as st
import re
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --- PAGE CONFIG ---
st.set_page_config(page_title="AI Resume Matcher", page_icon="🎯", layout="centered")

# --- CUSTOM STYLING ---
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stMetric {
        background-color: #1e2130;
        padding: 15px;
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🎯 AI Resume Job Matcher")
st.write("Upload a resume and paste a job description to see how well they align.")

# --- STEP 1: INPUTS ---
st.divider()
jd_text = st.text_area("📋 Paste the Job Description here:", height=200, placeholder="Eg. Looking for a Python Developer with experience in...")

uploaded_file = st.file_uploader("📂 Upload your Resume (PDF)", type="pdf")

# --- STEP 2: PROCESSING ENGINE ---
def extract_text(pdf_file):
    """Extracts text from an uploaded PDF file."""
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

def get_keywords(text):
    """Simple NLP to find top technical keywords."""
    # Remove special characters and split into words
    words = re.findall(r'\w+', text.lower())
    # Common 'boring' words to ignore
    stop_words = set(['the', 'and', 'for', 'with', 'your', 'this', 'that', 'from', 'about', 'will', 'must', 'have', 'experience', 'work', 'team', 'ability'])
    # Keep words longer than 3 chars that aren't stop words
    filtered = [w for w in words if w not in stop_words and len(w) > 3]
    return Counter(filtered).most_common(5)

# --- STEP 3: EXECUTION ---
if uploaded_file and jd_text:
    if st.button("Analyze Match"):
        with st.spinner("AI is crunching the data..."):
            
            # Extract Resume Text
            resume_text = extract_text(uploaded_file)
            
            # NLP Keyword Extraction
            keywords = get_keywords(jd_text)
            
            # Calculate Similarity Score
            content = [resume_text, jd_text]
            cv = TfidfVectorizer()
            matrix = cv.fit_transform(content)
            similarity_matrix = cosine_similarity(matrix)
            score = similarity_matrix[0][1] * 100

            # --- STEP 4: RESULTS DISPLAY ---
            st.divider()
            
            # Show Keywords
            st.subheader("🔍 Top Keywords Identified")
            cols = st.columns(5)
            for i, (word, count) in enumerate(keywords):
                cols[i].metric(label=f"Keyword {i+1}", value=word)

            # Show Final Score
            st.header(f"Match Score: {score:.2f}%")
            
            # Progress Bar for Visual Impact
            st.progress(score / 100)

            # Logic-based Feedback
            if score > 70:
                st.balloons()
                st.success("🔥 Excellent Match! Your resume is highly optimized for this role.")
            elif score > 40:
                st.warning("⚡ Good Match. Try adding more of the keywords above to hit 70%+")
            else:
                st.error("📉 Low Match. You may need to rework your resume to focus on the job's core requirements.")
else:
    st.info("💡 Pro Tip: Make sure you have both the Job Description and the PDF uploaded to start.")