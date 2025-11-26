import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Load saved model
model = tf.keras.models.load_model('plant_disease_model.h5')

# Load and preprocess test image
img_path = 'test_sample_images/sample2d.jpg'  # path to a single test image
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0  # normalize

# Predict
predictions = model.predict(img_array)
class_index = np.argmax(predictions[0])

# Map class index to label
class_labels = list(os.listdir('dataset/train'))
print(f"Prediction: {class_labels[class_index]}")
