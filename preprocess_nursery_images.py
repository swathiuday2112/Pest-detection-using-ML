import cv2
import os
import numpy as np

# Input and output directories
input_dir = 'test_sample_images/kct_nursery'
output_dir = 'test_sample_images/nursery_preprocessed'
os.makedirs(output_dir, exist_ok=True)

# Target size for your ML model
TARGET_SIZE = (128, 128)

for filename in os.listdir(input_dir):
    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
        img_path = os.path.join(input_dir, filename)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Skipping unreadable file: {filename}")
            continue

        # Convert to RGB for consistent color space
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Simple background masking using color threshold (helps crop out soil/background)
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        # Mask to keep greenish areas (tune if needed)
        lower_green = np.array([25, 40, 40])
        upper_green = np.array([100, 255, 255])
        mask = cv2.inRange(hsv, lower_green, upper_green)

        # Find contours of the leaf region
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            # Take largest contour (assumed to be the leaf)
            c = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            cropped = img_rgb[y:y+h, x:x+w]
        else:
            cropped = img_rgb  # fallback: no contour found, use original

        # Resize to model input size
        resized = cv2.resize(cropped, TARGET_SIZE)

        # Save processed image
        save_path = os.path.join(output_dir, filename)
        cv2.imwrite(save_path, cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))

        print(f"Processed and saved: {save_path}")

print("\n✅ All nursery images preprocessed and saved in 'nursery_preprocessed' folder.")
