import streamlit as st
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import numpy as np

# Set page configurations
st.set_page_config(
    page_title="Fake Image Detector",
    page_icon="🕵️",
    layout="centered"
)

# Cache the model loading process so it doesn't reload on every interaction
@st.cache_resource
def load_classification_model():
    """Loads the pre-trained EfficientNet model for Fake Image Detection."""
    model_path = "fake_image_detector_model.keras"
    model = tf.keras.models.load_model(model_path)
    return model

def prepare_image(image):
    """Preprocesses the image for the EfficientNetB0 model."""
    # Ensure image is in RGB format (removes alpha channel if PNG)
    if image.mode != "RGB":
        image = image.convert("RGB")
        
    # Resize to match the training configuration
    image = image.resize((256, 256))
    
    # Convert to array and expand dimensions to match (batch_size, height, width, channels)
    img_array = img_to_array(image)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Apply EfficientNet's specific preprocessing
    img_array = preprocess_input(img_array)
    return img_array

def main():
    st.title("🕵️ Fake Image Detector (Deep Learning)")
    st.markdown("""
        Upload an image to identify whether it is **Real** or **Fake** (AI-generated/manipulated). 
        The prediction is powered by an EfficientNetB0-based Neural Network.
    """)
    
    # Load model
    try:
        with st.spinner("Loading the Deep Learning model..."):
            model = load_classification_model()
    except Exception as e:
        st.error(f"Failed to load the model. Ensure 'fake_image_detector_model.keras' is in the directory.\nError: {e}")
        return

    # Image upload configuration
    uploaded_file = st.file_uploader("Choose an image (JPEG/PNG/WEBP)", type=["jpg", "jpeg", "png", "webp"])
    
    if uploaded_file is not None:
        # Display the uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_container_width=True)
        
        # Add a central prediction button
        if st.button("🔍 Analyze Image", type="primary", use_container_width=True):
            try:
                with st.spinner("Running inference through the DL model..."):
                    processed_image = prepare_image(image)
                    
                    # Get prediction
                    # Model outputs a single sigmoid value since it was trained with class_mode="binary"
                    # Default ImageDataGenerator flow_from_directory ordering:
                    # 'fake' -> index 0
                    # 'real' -> index 1
                    prediction_score = model.predict(processed_image)[0][0]
                    
                    # Convert score to percentages
                    prob_real = prediction_score * 100
                    prob_fake = (1.0 - prediction_score) * 100
                    
                    st.divider()
                    st.subheader("Prediction Results")
                    
                    if prediction_score >= 0.5:
                        st.success(f"✅ This image is classified as **REAL**.")
                        st.metric(label="Confidence (Real)", value=f"{prob_real:.2f}%")
                    else:
                        st.error(f"🚫 This image is classified as **FAKE**.")
                        st.metric(label="Confidence (Fake)", value=f"{prob_fake:.2f}%")
                        
                    # Visual probability bar
                    st.write("**Real vs Fake Likelihood:**")
                    st.progress(float(prediction_score), text=f"Probability of being Real: {prob_real:.1f}%")
                    
            except Exception as e:
                st.error(f"An error occurred during prediction: {e}")

if __name__ == "__main__":
    main()
