import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Load the trained model
model = tf.keras.models.load_model('plant_disease_model.h5')


train_dir = 'dataset/train'
class_labels = sorted(os.listdir(train_dir))

# Path to the test image
img_path = 'test_sample_images/sample6d.jpg'  
img_path2 = 'test_sample_images/sample7h.jpg'  


def predict(img_path):
    # Load and preprocess the image
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # normalize

    # Run prediction
    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100

    # Result
    print("--------------------------------------------------")
    print(f"Prediction: {class_labels[predicted_class]}")
    print(f"Confidence: {confidence:.2f}%")
    print("--------------------------------------------------")

   
    import matplotlib.pyplot as plt
    plt.imshow(image.load_img(img_path))
    plt.title(f"Prediction: {class_labels[predicted_class]} ({confidence:.1f}%)")
    plt.axis('off')
    plt.show()

input("Model loaded.. press enter to see the results : ")
predict(img_path)
