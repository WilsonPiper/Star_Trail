import cv2
import glob

image_folder = 'small_images/'
images = sorted(glob.glob(f"{image_folder}/*.jpg"))

target_size = (1900, 1267)  

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter("output.mp4", fourcc, 15, target_size)

for img_path in images:
    img = cv2.imread(img_path)
    img = cv2.resize(img, target_size)
    video.write(img)

video.release()
