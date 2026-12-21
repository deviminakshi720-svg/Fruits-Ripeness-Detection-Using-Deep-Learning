
import json
import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image

# ==========================================
# 1. PAGE SETTINGS
# ==========================================

st.set_page_config(
    page_title="Fruit Ripeness Detection",
    page_icon="🍌",
    layout="centered"
)

st.title("🍌 Fruit Ripeness Detection")
st.write(
    "Upload a fruit image to predict whether it is "
    "unripe, ripe, overripe, or rotten."
)

MODEL_PATH = "saved_model/best_fruit_model.keras"  ## MobileNet
CLASS_PATH = "saved_model/class_names.json"

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

try:
    model = load_model()

    with open(CLASS_PATH, "r") as f:
        class_names = json.load(f)

except Exception as e:
    st.error(
        "Could not load the saved model. "
        "Run train_model.py first and check the saved_model folder."
    )
    st.stop()

st.success("Trained model loaded successfully!")

# ==========================================
# 3. UPLOAD IMAGE
# ==========================================

uploaded_file = st.file_uploader(
    "Choose a fruit image",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Fruit Image",
        use_container_width=True
    )

    # ==========================================
    # 4. PREDICTION
    # ==========================================

    if st.button("Predict Ripeness"):

        image_resized = image.resize((224, 224))

        image_array = np.array(
            image_resized,
            dtype=np.float32
        )

        image_array = np.expand_dims(image_array, axis=0)

        predictions = model.predict(
            image_array,
            verbose=0
        )[0]

        predicted_index = int(np.argmax(predictions))
        predicted_class = class_names[predicted_index]
        confidence = float(predictions[predicted_index]) * 100

        # ==========================================
        # 5. DISPLAY RESULTS
        # ==========================================

        st.subheader("Prediction Result")

        st.success(
            f"Predicted Ripeness: {predicted_class.title()}"
        )

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        st.caption(
            "Confidence is the model's predicted probability, "
            "not a guarantee that the prediction is correct."
        )

        st.subheader("Class Probabilities")

        for name, probability in zip(class_names, predictions):
            percentage = float(probability) * 100

            st.write(f"**{name.title()}**: {percentage:.2f}%")
            st.progress(float(probability))
