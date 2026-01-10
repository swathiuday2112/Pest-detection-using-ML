#  predict_leaf_with_infection_matplotlib.py

import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import cv2
import matplotlib.pyplot as plt

# Load the trained model
model = tf.keras.models.load_model('plant_disease_model.h5')

train_dir = 'dataset/train'
class_labels = sorted(os.listdir(train_dir))

# Path to the test image
img_path = 'test_sample_images/sample9d.jpg'


# -------------------------------------------------------------
# Function to calculate infection percentage using OpenCV (from code 2)
# -------------------------------------------------------------
def calculate_infection_percentage_and_overlay(img_path):
    image_cv = cv2.imread(img_path)
    image_cv = cv2.resize(image_cv, (400, 400))   # fix size
    hsv = cv2.cvtColor(image_cv, cv2.COLOR_BGR2HSV)

    # Healthy green leaf mask
    lower_green = np.array([25, 40, 40])
    upper_green = np.array([90, 255, 255])
    leaf_mask = cv2.inRange(hsv, lower_green, upper_green)

    # Diseased (brown / black) mask
    lower_brown = np.array([10, 30, 20])
    upper_brown = np.array([35, 255, 200])
    brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)

    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 60])
    black_mask = cv2.inRange(hsv, lower_black, upper_black)

    # Combine brown and black regions
    infection_mask = cv2.bitwise_or(brown_mask, black_mask)

    # Morphological cleanup
    kernel = np.ones((5, 5), np.uint8)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)
    infection_mask = cv2.morphologyEx(infection_mask, cv2.MORPH_CLOSE, kernel)

    # Infection percentage
    total_leaf_pixels = cv2.countNonZero(leaf_mask)
    if total_leaf_pixels == 0:
        print("⚠️ No green area detected. Possibly background or non-leaf image.")
        infected_pixels = cv2.countNonZero(infection_mask)
        total_pixels = image_cv.shape[0] * image_cv.shape[1]
        infection_percentage = (infected_pixels / total_pixels) * 100
    else:
        infected_pixels = cv2.countNonZero(cv2.bitwise_and(infection_mask, leaf_mask))
        infection_percentage = (infected_pixels / total_leaf_pixels) * 100

    # Create red overlay visualization
    overlay = image_cv.copy()
    overlay[infection_mask > 0] = [0, 0, 255]  # mark infection in red
    result = cv2.addWeighted(image_cv, 0.7, overlay, 0.3, 0)

    return infection_percentage, result  # result is BGR 400x400


# -------------------------------------------------------------
def predict(img_path):
    # Load and preprocess the image for the model
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # normalize

    # Run prediction
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100
    class_name = class_labels[predicted_class]

    print("--------------------------------------------------")
    print(f"Prediction: {class_name}")
    print(f"Confidence: {confidence:.2f}%")

    # -------- Figure 1: Original image with prediction + confidence --------
    # Load original image (resized to 400x400 for consistent dimensions)
    original_cv = cv2.imread(img_path)
    original_cv = cv2.resize(original_cv, (400, 400))
    original_rgb = cv2.cvtColor(original_cv, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(5, 5))
    plt.imshow(original_rgb)
    plt.title(f"Prediction: {class_name} ({confidence:.1f}%)")
    plt.axis('off')

    # -------- Figure 2: Infection overlay (only if diseased) ------------
    if "diseased" in class_name.lower():

        infection_percentage, overlay_bgr = calculate_infection_percentage_and_overlay(img_path)
        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(5, 5))
        plt.imshow(overlay_rgb)
        plt.title(f"Infection Percentage: {infection_percentage:.2f}%")
        plt.axis('off')

        print(f"Infection Percentage: {infection_percentage:.2f}%")
        
    print("--------------------------------------------------")

    # Show all open figures at once
    plt.show()


# -------------------------------------------------------------
input("Model loaded.. press enter to see the results : ")
predict(img_path)
