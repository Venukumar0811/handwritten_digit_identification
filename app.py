from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

app = Flask(__name__)

# Load trained ANN model
model = load_model("handwritten_digit_ann_model.h5")

# Ensure upload folder exists
UPLOAD_FOLDER = 'static/uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def home():
    return render_template('index.html', prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template('index.html', prediction="No file uploaded")

    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', prediction="No selected file")

    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # Load and preprocess image
    img = Image.open(filepath).convert('L')   # convert to grayscale
    img = img.resize((28, 28))                # resize to 28x28 pixels
    img_array = np.array(img)
    img_array = 255 - img_array               # invert if background is white
    img_array = img_array / 255.0             # normalize
    img_array = img_array.reshape(1, 28, 28)  # reshape for model input

    # Predict digit
    prediction = model.predict(img_array)
    digit = np.argmax(prediction)

    return render_template('index.html', prediction=f"Predicted Digit: {digit}", image_path=filepath)

if __name__ == '__main__':
    app.run(debug=True)
