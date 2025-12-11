import streamlit as st
from PIL import Image
from ultralytics import YOLO
import cv2

st.set_page_config(page_title="AI Detective", layout="centered")
st.title("AI Detective/Object Detection")
st.caption("Upload an image and let AI detect the object in the image.")

@st.cache_resource
def load_model():
  return YOLO('yolov8n.pt')

model = load_model()
uploaded_file = st.file_uploader("Choose Image", type=["jpg", "png", "jpeg"])
if uploaded_file:
  image = Image.open(uploaded_file)
  col1, col2 = st.columns(2)

  with col1:
    st.write("Original Image")
    st.image(image)
  if st.button("Detect Objects"):
    with st.spinner("AI detecting"):
      result = model(image)

      res_plotted = result[0].plot()
      res_plotted = cv2.cvtColor(res_plotted, cv2.COLOR_BGR2RGB)
    with col2:
      st.write("AI result")
      st.image(res_plotted)

    print(model.names)
    st.success("Detected:" + ", ".join([model.names[int(c)] for c in result[0].boxes.cls]))