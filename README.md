# Handwritten Digit Sequence Recognition

A Streamlit app that recognizes sequences of handwritten digits from an uploaded image.

## Features
- Upload an image containing multiple handwritten digits
- Automatically detects individual digits using OpenCV
- Predicts the sequence using a CNN trained on MNIST
- Displays the predicted sequence and bounding boxes around digits

## Technologies
- Python
- TensorFlow (Keras)
- OpenCV
- Streamlit
- NumPy

## How to Run
1. Clone the repository:
bash
git clone <https://github.com/Vaishnavi110426/CodeClauseInternship_--Handwritten-Digits-Recognition/>

Create a virtual environment and activate it:

python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Mac/Linux


Install dependencies:

pip install -r requirements.txt


Run the Streamlit app:

streamlit run app.py

Demo

Upload an image with multiple handwritten digits to see the predicted sequence.

Learnings

Image preprocessing with OpenCV

Contour detection and sequence extraction

CNN-based digit recognition

Building interactive web apps with Streamlit
