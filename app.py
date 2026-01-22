import streamlit as st
import torch
import torch.nn as nn
import pickle
import numpy as np

# Define the model architecture
class WineModel(nn.Module):
    def __init__(self):
        super(WineModel, self).__init__()
        self.fc1 = nn.Linear(2, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 3)  # 3 classes
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Load model and scaler
@st.cache_resource
def load_model_and_scaler():
    model = WineModel()
    model.load_state_dict(torch.load("model.pth"))
    model.eval()
    
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    
    return model, scaler

# Load model and scaler
model, scaler = load_model_and_scaler()

# Streamlit UI
st.title("🍷 Wine Classification Prediction")
st.markdown("Enter wine properties to predict the wine class")

col1, col2 = st.columns(2)

with col1:
    alcohol = st.number_input("Alcohol Content (%)", min_value=0.0, value=10.0, step=0.1)

with col2:
    color = st.number_input("Color Intensity", min_value=0.0, value=5.0, step=0.1)

if st.button("🔍 Predict Wine Class", use_container_width=True):
    # Normalize input
    input_data = np.array([[alcohol, color]])
    input_normalized = scaler.transform(input_data)
    
    # Make prediction
    input_tensor = torch.FloatTensor(input_normalized)
    with torch.no_grad():
        outputs = model(input_tensor)
        prediction = torch.argmax(outputs, dim=1).item()
        confidence = torch.softmax(outputs, dim=1)[0][prediction].item()
    
    # Display result
    st.markdown("---")
    col1, col2 = st.columns(2)
    
    with col1:
        st.success(f"🎯 **Wine Class: {prediction + 1}**")
        st.write(f"Confidence: {confidence*100:.2f}%")
    
    with col2:
        st.metric("Prediction Score", f"{confidence:.4f}")
