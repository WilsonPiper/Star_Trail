import cv2
import os

input_folder = 'change_this_directory'
output_folder = 'small_images'
scale_percent = 20  # percent of original size
image_type = '.jpg' #adjust if needed

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

files = [f for f in os.listdir(input_folder) if f.endswith((image_type))]

for filename in files:
    img = cv2.imread(os.path.join(input_folder, filename))
    
    width = int(img.shape[1] * scale_percent / 100)
    height = int(img.shape[0] * scale_percent / 100)
    dim = (width, height)
    
    resized = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(output_folder, filename), resized)

print(f"Resize finshed")
