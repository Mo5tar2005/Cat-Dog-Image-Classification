import streamlit as st
from PIL import Image
from main import predict_cat_dog


st.title("Cat vs Dog Classifier")

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Image"
    )

    if st.button("Predict"):

        result, confidence = predict_cat_dog(image)

        st.success(f"Prediction: {result}")