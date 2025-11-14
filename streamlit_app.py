import streamlit as st
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers
import os

st.set_page_config(page_title="Pneumonia Detection", page_icon="🫁")

st.title("🫁 Pneumonia Detection from Chest X-Rays")
st.markdown("""
**⚠️ MEDICAL DISCLAIMER:** This is a research/educational tool only. NOT for clinical use. 
Do not use for medical diagnosis. Always consult qualified healthcare professionals.
""")

IMG_SIZE = (224, 224)

@st.cache_resource
def load_model():
    model_path = "pneumonia_model_best.h5"
    if not os.path.exists(model_path):
        st.error(f"Model file not found: {model_path}")
        st.stop()
    
    base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(*IMG_SIZE, 3))
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    model = keras.Model(inputs, outputs)
    model.load_weights(model_path)
    return model, base_model

def preprocess_image(img):
    if isinstance(img, Image.Image):
        img = np.array(img.convert('RGB'))
    else:
        img = np.array(img)
    
    img = cv2.resize(img, IMG_SIZE)
    img = img.astype(np.float32) / 255.0
    return img

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = keras.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )
    
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]
    
    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def overlay_heatmap(img, heatmap, alpha=0.4):
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    img_uint8 = np.uint8(255 * img)
    superimposed_img = cv2.addWeighted(img_uint8, 1-alpha, heatmap, alpha, 0)
    return superimposed_img

def predict_image(img_path_or_array, model, base_model):
    if isinstance(img_path_or_array, str):
        img = cv2.imread(img_path_or_array)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img = img_path_or_array
    
    img = preprocess_image(img)
    img_array = np.expand_dims(img, axis=0)
    
    pred_proba = model.predict(img_array, verbose=0)[0][0]
    label = 'PNEUMONIA' if pred_proba > 0.5 else 'NORMAL'
    confidence = float(pred_proba if label == 'PNEUMONIA' else 1 - pred_proba)
    
    last_conv_layer_name = None
    print(f"========Layer Name {layer.name}=========")
    for layer in reversed(base_model.layers):
        try:
            output_shape = layer.output_shape
            if output_shape and len(output_shape) == 4:
                last_conv_layer_name = layer.name
                break
        except (AttributeError, TypeError):
            try:
                if hasattr(layer, 'output') and layer.output is not None:
                    output_shape = layer.output.shape
                    if output_shape and len(output_shape) == 4:
                        last_conv_layer_name = layer.name
                        break
            except:
                continue
    
    if last_conv_layer_name:
        heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=0)
        heatmap_resized = cv2.resize(heatmap, IMG_SIZE)
        gradcam_overlay = overlay_heatmap(img, heatmap_resized)
    else:
        gradcam_overlay = None
    
    return label, confidence, gradcam_overlay

model, base_model = load_model()

uploaded_file = st.file_uploader("Upload Chest X-Ray Image", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption="Uploaded X-Ray", use_container_width=True)
    
    with col2:
        if st.button("Analyze"):
            with st.spinner("Analyzing..."):
                label, confidence, heatmap = predict_image(image, model, base_model)
            
            st.success(f"**Prediction:** {label}")
            st.info(f"**Confidence:** {confidence:.2%}")
            
            if heatmap is not None:
                st.image(heatmap, caption="Grad-CAM Heatmap Overlay", use_container_width=True)

st.markdown("---")
st.markdown("**Privacy Note:** Images are processed locally and not stored.")

