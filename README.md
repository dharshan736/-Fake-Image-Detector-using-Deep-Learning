# Fake Image Detector

This is a Streamlit web application that uses a Deep Learning Neural Network (based on EfficientNetB0) to classify uploaded images as either **Real** or **Fake** (AI-generated or manipulated).

## Steps to Run the Project

The dataset used to train this model can be found at: [Dataset Link](https://www.kaggle.com/datasets/fredericksalako/real-and-fake-images)

Follow these instructions to set up and run the application on your local machine:

1. **Install the Required Dependencies**
   Ensure you have Python installed. Open your terminal or command prompt, navigate to the project folder, and install the necessary libraries:
   ```bash
   pip install streamlit tensorflow pillow numpy
   ```

2. **Run the Training Model**
   You need to run the `.py` file to create your model architecture:
   ```bash
   python model.py
   ```

3. **Run the Streamlit App**
   Start the application by executing the following command in your terminal:
   ```bash
   streamlit run app.py
   ```

4. **Use the Application**
   The application should automatically open in your default web browser (usually at `http://localhost:8501`). You can now upload JPEG, PNG, or WEBP images to let the model determine if they are real or fake.
