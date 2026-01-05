import cv2
import os
import numpy as np

# Folder containing your 100 images
folder = "/Users/lxl/Desktop/Photos/2025.11 Cali/Yosemite/Star_Trail/small_images"
files = sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.endswith('.jpg')])

# Read the first image as the base
base_image = cv2.imread(files[0])

for file in files[1:]:
    next_image = cv2.imread(file)
    base_image = np.maximum(base_image, next_image)

cv2.imwrite('star_trail_result.jpg', base_image)