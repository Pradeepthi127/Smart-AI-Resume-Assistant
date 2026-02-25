import streamlit as st
import os
from rag_pipeline import create_vector_store, get_answer


import base64

def get_base64_video(video_path):
    with open(video_path, "rb") as video_file:
        video_bytes = video_file.read()
    return base64.b64encode(video_bytes).decode()

video_base64 = get_base64_video("demo.mp4")

st.markdown(f"""
<style>
.video-container {{
    position: relative;
    height: 400px;
    overflow: hidden;
    border-radius: 15px;
    margin-bottom: 30px;
}}

.video-container video {{
    position: absolute;
    top: 50%;
    left: 50%;
    min-width: 100%;
    min-height: 100%;
    transform: translate(-50%, -50%);
    object-fit: cover;
}}

.video-overlay {{
    position: relative;
    z-index: 1;
    text-align: center;
    padding-top: 120px;
    color: white;
    font-size: 38px;
    font-weight: bold;
    background: rgba(0, 0, 0, 0.45);
    height: 100%;
}}
</style>

<div class="video-container">
    <video autoplay muted loop>
        <source src="data:video/mp4;base64,{video_base64}" type="video/mp4">
    </video>
    <div class="video-overlay">
        🧠 Smart AI Resume Assistant
        <br>
        <span style="font-size:18px;font-weight:normal;">
       

</div>
""", unsafe_allow_html=True)

# -------------------------
# Upload Resume Section
# -------------------------

uploaded_files = st.file_uploader(
    "Upload Resume PDFs",
    type="pdf",
    accept_multiple_files=True
)

if st.button("📂 Create Resume Knowledge Base"):
    if uploaded_files:
        file_paths = []

        for file in uploaded_files:
            path = file.name
            with open(path, "wb") as f:
                f.write(file.read())
            file_paths.append(path)

        create_vector_store(file_paths)
        st.success("Resume database created successfully!")

# -------------------------
# Initialize Chat History
# -------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# -------------------------
# Submit Question Function
# -------------------------

def submit_question():
    if st.session_state.hr_query.strip() != "":
        question = st.session_state.hr_query
        answer = get_answer(question)

        st.session_state.chat_history.append(("HR", question))
        st.session_state.chat_history.append(("Assistant", answer))

        st.session_state.hr_query = ""

# -------------------------
# Input Box (As It Is)
# -------------------------

st.text_input(
    "Ask HR-related question",
    key="hr_query",
    on_change=submit_question
)

# -------------------------
# Display Chat History
# -------------------------

for i in range(len(st.session_state.chat_history)):
    role, message = st.session_state.chat_history[i]

    if role == "HR":
        col1, col2 = st.columns([6, 1])

        with col1:
            st.markdown(f"**HR:** {message}")

        with col2:
            # Show Clear button only next to latest HR question
            if i == len(st.session_state.chat_history) - 2:
                if st.button("🗑 Clear Chat"):
                    st.session_state.chat_history = []
                    st.rerun()

    else:
        st.markdown(f"**Assistant:** {message}")