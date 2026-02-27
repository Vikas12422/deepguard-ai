import os
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.efficientnet import preprocess_input

app = Flask(__name__)

import os
import gdown

MODEL_PATH = "ai_image_model.h5"

if not os.path.exists(MODEL_PATH):
    url = "https://drive.google.com/file/d/18vknPhSjKCaqjEcEofi9XYJTGLOLV6xk/view?usp=drive_link"
    gdown.download(url, MODEL_PATH, quiet=False)
# Load trained model
model = load_model("best_model.h5")

IMG_SIZE = 224

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    confidence = None
    filename = None

    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html")

        file = request.files["file"]

        if file.filename == "":
            return render_template("index.html")

        # Save uploaded image
        upload_path = os.path.join("static", file.filename)
        file.save(upload_path)
        filename = file.filename

        # Preprocess image
        img = image.load_img(upload_path, target_size=(IMG_SIZE, IMG_SIZE))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)

        # Prediction
        prediction = model.predict(img_array)[0][0]

        if prediction > 0.5:
            result = "Real Image"
            confidence = round(prediction * 100, 2)
        else:
            result = "AI Generated Image"
            confidence = round((1 - prediction) * 100, 2)

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        filename=filename
    )


if __name__ == "__main__":
    app.run(debug=True)