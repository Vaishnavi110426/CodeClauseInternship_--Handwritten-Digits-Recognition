import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# Load pre-trained CNN model
model = load_model("mnist_cnn.h5")

st.title("✍️ Handwritten Digit Sequence Recognition")
st.write("Upload an image with multiple handwritten digits and see the predicted sequence.")

uploaded_file = st.file_uploader("Choose an image...", type=["png","jpg","jpeg"])
if uploaded_file is not None:
    # Convert uploaded file to OpenCV format
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    # Find contours of digits
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    digit_boxes = [cv2.boundingRect(c) for c in contours]
    # Sort boxes left-to-right
    digit_boxes = sorted(digit_boxes, key=lambda x: x[0])

    sequence = ""
    for box in digit_boxes:
        x, y, w, h = box
        digit = thresh[y:y+h, x:x+w]

        # 1️⃣ Resize while preserving aspect ratio
        h_old, w_old = digit.shape
        if h_old > w_old:
            new_h = 20
            new_w = int(w_old * (20 / h_old))
        else:
            new_w = 20
            new_h = int(h_old * (20 / w_old))
        digit = cv2.resize(digit, (new_w, new_h))

        # 2️⃣ Pad digit to 28x28
        pad_top = (28 - new_h) // 2
        pad_bottom = 28 - new_h - pad_top
        pad_left = (28 - new_w) // 2
        pad_right = 28 - new_w - pad_left
        digit = np.pad(digit, ((pad_top, pad_bottom), (pad_left, pad_right)), "constant", constant_values=0)

        # 3️⃣ Apply morphological operations to clean small gaps
        kernel = np.ones((2,2), np.uint8)
        digit = cv2.dilate(digit, kernel, iterations=1)

        # 4️⃣ Normalize and reshape for CNN
        digit = digit.astype("float32") / 255.0
        digit = np.expand_dims(digit, axis=-1)
        digit = np.expand_dims(digit, axis=0)

        # 5️⃣ Predict
        pred = model.predict(digit)
        sequence += str(np.argmax(pred))

        # Draw rectangle and predicted digit on original image
        cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(img, str(np.argmax(pred)), (x,y-10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    # Display result
    st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Processed Image", use_column_width=True)
    st.success(f"Predicted Digit Sequence: {sequence}")
