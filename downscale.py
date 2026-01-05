import cv2
import os

input_folder = '/Users/lxl/Desktop/Star_Trail/11'
output_folder = 'small_images'
scale_percent = 20  # percent of original size

if not os.path.exists(output_folder):
    os.makedirs(output_folder)

files = [f for f in os.listdir(input_folder) if f.endswith(('.jpg', '.png'))]

for filename in files:
    # 1. Read
    img = cv2.imread(os.path.join(input_folder, filename))
    
    # 2. Calculate new dimensions
    width = int(img.shape[1] * scale_percent / 100)
    height = int(img.shape[0] * scale_percent / 100)
    dim = (width, height)
    
    # 3. Resize (Use INTER_AREA for shrinking!)
    resized = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
    
    # 4. Save
    cv2.imwrite(os.path.join(output_folder, filename), resized)
    print(f"Resized {filename}")

print("All done!")