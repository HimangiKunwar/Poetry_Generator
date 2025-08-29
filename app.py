import streamlit as st
from text_generator import generate_text
import base64

# Set page configuration
st.set_page_config(page_title="Poetic Text Generator", layout="centered")

# Inline CSS
def local_css():
    st.markdown("""
        <style>
        body {
            background-image: url("background.jpg");
            background-size: cover;
            background-repeat: no-repeat;
            background-attachment: fixed;
            font-family: 'Segoe UI', sans-serif;
        }

        h1 {
            color: #ffffff;
            text-align: center;
            font-size: 3em;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.6);
            margin-bottom: 30px;
        }

        textarea, .stTextInput input {
            background-color: rgba(255,255,255,0.85) !important;
            border-radius: 8px;
            padding: 10px;
            font-size: 16px;
            color: #000000;
        }

        .stButton>button {
            background-color: #e91e63;
            color: white;
            border: none;
            border-radius: 10px;
            padding: 10px 20px;
            font-size: 16px;
            transition: background-color 0.3s ease;
            margin-top: 15px;
        }

        .stButton>button:hover {
            background-color: #c2185b;
        }
        </style>
    """, unsafe_allow_html=True)

# App Title
st.title("🌸 Poetic Text Generator")

def add_bg_from_local(image_file):
    with open(image_file, "rb") as image:
        encoded = base64.b64encode(image.read()).decode()
    css = f"""
    <style>
    .stApp {{
        background-image: url("data:image/jpg;base64,{encoded}");
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

add_bg_from_local('background.jpg') 

# Input Section
seed = st.text_input("Enter the seed text:", "without you,")
temp = st.slider("Creativity (Temperature)", 0.2, 1.2, 0.7)
length = st.slider("Poem Length", 100, 1000, 300, step=50)

# Generate Poem
if st.button("Generate Poem"):
    result = generate_text(seed, length=length, temperature=temp)
    st.text_area("Your Poem:", result, height=400)
