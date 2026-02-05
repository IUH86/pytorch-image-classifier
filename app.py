import streamlit as st
import torch
from model import SimpleCNN
from PIL import Image
import torchvision.transforms as transforms

st.title("Image Classification Tool")

# Load our trained "brain"
@st.cache_resource
def load_model():
    model = SimpleCNN()
    model.load_state_dict(torch.load('model_weights.pth'))
    model.eval()
    return model

model = load_model()

uploaded_file = st.file_uploader("Choose an image...", type="jpg")

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image.', use_column_width=True)
    st.write("Classifying...")
    # (Prediction logic goes here)

# 1. Resize and transform the image to match training data
    preprocess = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    img_tensor = preprocess(image).unsqueeze(0) # Add a 'batch' dimension

    # 2. Make the prediction
    with torch.no_grad():
        output = model(img_tensor)
        _, predicted = torch.max(output, 1)

    # 3. Map the number back to a word
    classes = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    st.success(f"Prediction: {classes[predicted.item()]}")