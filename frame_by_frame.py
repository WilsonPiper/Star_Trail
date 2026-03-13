import cv2
import glob
import os
import numpy as np
image_folder = 'small_images/'
output_dir = 'output_vid_naive.mp4'
import matplotlib.pyplot as plt

images = sorted(glob.glob(f"{image_folder}/*.jpg"))
files = sorted([os.path.join(image_folder, f) for f in os.listdir(image_folder) if f.endswith('.jpg')])

base_image = cv2.imread(files[0])
base_mean = base_image.mean()
target_size = (base_image.shape[1], base_image.shape[0])
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(output_dir, fourcc, 30, target_size)

# Start writing pictures to video
video.write(base_image)

avg_pixel = base_image.mean()
avg_pixel_list = [avg_pixel]
for file in files[1:]:
    next_image = cv2.imread(file)
    next_mean = next_image.mean()

    # scale brightness
    scale = base_mean / (next_mean + 1e-6)
    next_image = next_image * scale
    next_image = np.clip(next_image, 0, 255).astype(np.uint8)
    base_image = np.maximum(base_image, next_image)
    video.write(base_image)
    avg_pixel = base_image.mean()
    avg_pixel_list.append(avg_pixel)

plt.figure()
plt.plot(avg_pixel_list)
plt.xlabel("Frame")
plt.ylabel("Average Pixel Value")
plt.title("Brightness Growth Over Time")

plt.savefig('avg_pixel_plot_naive.png', dpi=300)
plt.show()

video.release()