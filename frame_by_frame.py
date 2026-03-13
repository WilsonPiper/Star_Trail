import cv2
import glob
import os
import numpy as np
image_folder = 'small_images/'
output_dir = 'output_vid.mp4'
images = sorted(glob.glob(f"{image_folder}/*.jpg"))
files = sorted([os.path.join(image_folder, f) for f in os.listdir(image_folder) if f.endswith('.jpg')])

base_image = cv2.imread(files[0])
target_size = (base_image.shape[1], base_image.shape[0])
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(output_dir, fourcc, 30, target_size)

# Start writing pictures to video
video.write(base_image)

for file in files[1:]:
    next_image = cv2.imread(file)
    base_image = np.maximum(base_image, next_image)
    video.write(base_image)

video.release()
