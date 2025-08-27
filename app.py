import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image

# Load model
model = load_model("brain_tumor_cnn.h5")

st.title("Brain Tumor Detection")
st.write("Upload a brain MRI image to check for tumor presence.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg","png","jpeg"])
if uploaded_file is not None:
    img = Image.open(uploaded_file).convert('RGB')
    st.image(img, caption='Uploaded Image', use_column_width=True)
    
    img = img.resize((128,128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    prediction = model.predict(img_array)[0][0]
    if prediction > 0.5:
        st.error(f"Tumor Detected! (Confidence: {prediction:.2f})")
    else:
        st.success(f"No Tumor Detected! (Confidence: {1-prediction:.2f})")
