import streamlit as st
import tensorflow as tf
import numpy as np

import utils.transport
import utils.session
##model prediction
def model_prediction(test_image):
    model = tf.keras.models.load_model(r"C:\Users\mdsad\OneDrive\Documents\AIESP\Plant_Dataset\trained_model.keras")
    image  =  tf.keras.preprocessing.image.load_img(test_image, target_size=(128, 128))
    input_arr = tf.keras.preprocessing.image.img_to_array(image)
    input_arr = np.array([input_arr])
    predictions = model.predict(input_arr)
    result_index = np.argmax(predictions)
    return result_index

##Sidebar
st.sidebar.title("Dashboard")
app_mode = st.sidebar.selectbox("Select Page", ["Home", "About","Disease Recognition"])

##Home Page
if app_mode == "Home":
    st.title("Welcome to Plant Disease Recognition")
    st.write("This is a simple web application that uses a trained model to predict plant diseases.")
    image_path = "Plant_Dataset\logo.jpg"
    st.image(image_path, caption="Plant Disease Recognition")

elif (app_mode == "About"):
    st.title("About")
    st.write("This application is developed to recognize plant diseases using a trained model.")
    st.write("The model is trained on a dataset of plant images and can predict the disease based on the input image.")
    st.write("The application is built using Streamlit and TensorFlow.")
    st.write("You can upload an image of a plant leaf to get the prediction.")
    st.write("The application is developed by Sourav.")
    st.write("Trained images : 70295")
    st.write("validation images: 17572 ")

elif (app_mode == "Disease Recognition"):
    st.title("Disease Recognition")
    st.write("Upload an image of a plant leaf to get the prediction.")
    test_image = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])
    if test_image is not None:
        st.image(test_image, caption="Uploaded Image", use_column_width=True)
        st.write("Classifying...")
        result_index = model_prediction(test_image)
        class_names = ['Apple___Apple_scab',
 'Apple___Black_rot',
 'Apple___Cedar_apple_rust',
 'Apple___healthy',
 'Blueberry___healthy',
 'Cherry_(including_sour)___Powdery_mildew',
 'Cherry_(including_sour)___healthy',
 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot',
 'Corn_(maize)___Common_rust_',
 'Corn_(maize)___Northern_Leaf_Blight',
 'Corn_(maize)___healthy',
 'Grape___Black_rot',
 'Grape___Esca_(Black_Measles)',
 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)',
 'Grape___healthy',
 'Orange___Haunglongbing_(Citrus_greening)',
 'Peach___Bacterial_spot',
 'Peach___healthy',
 'Pepper,_bell___Bacterial_spot',
 'Pepper,_bell___healthy',
 'Potato___Early_blight',
 'Potato___Late_blight',
 'Potato___healthy',
 'Raspberry___healthy',
 'Soybean___healthy',
 'Squash___Powdery_mildew',
 'Strawberry___Leaf_scorch',
 'Strawberry___healthy',
 'Tomato___Bacterial_spot',
 'Tomato___Early_blight',
 'Tomato___Late_blight',
 'Tomato___Leaf_Mold',
 'Tomato___Septoria_leaf_spot',
 'Tomato___Spider_mites Two-spotted_spider_mite',
 'Tomato___Target_Spot',
 'Tomato___Tomato_Yellow_Leaf_Curl_Virus',
 'Tomato___Tomato_mosaic_virus',
 'Tomato___healthy']
        st.write(f"Prediction: {class_names[result_index]}")
        