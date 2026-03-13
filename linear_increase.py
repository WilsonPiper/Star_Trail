import cv2
import os
import time
import numpy as np
import matplotlib.pyplot as plt

image_folder = 'small_images/'
output_dir = 'output_vid.mp4'

files = sorted([os.path.join(image_folder, f) for f in os.listdir(image_folder) if f.endswith('.jpg')])

BACKGROUND_PERCENTILE = 70
GAIN_MIN = 0.85
GAIN_MAX = 1.18
GAIN_SMOOTHING = 0.18
EPSILON = 1e-6
STAR_BLUR_SIGMA = 3.0
STAR_THRESHOLD = 8.0
STAR_SOFTNESS = 20.0
MAX_STAR_COMPONENT_AREA = 36


def compute_background_reference(gray_image, cutoff):
    background_pixels = gray_image[gray_image <= cutoff]
    return np.median(background_pixels)


def estimate_gain(gray_image, reference_background, cutoff):
    background_mask = gray_image <= cutoff
    background_pixels = gray_image[background_mask]
    frame_background = np.median(background_pixels)
    gain = reference_background / (frame_background + EPSILON)
    return float(np.clip(gain, GAIN_MIN, GAIN_MAX))


def apply_background_gain(frame, gray_image, gain, highlight_threshold):
    background_weight = np.clip(
        (highlight_threshold - gray_image) / (highlight_threshold + EPSILON),
        0.0,
        1.0,
    )
    gain_map = 1.0 + (gain - 1.0) * background_weight
    return np.clip(frame * gain_map[..., None], 0, 255)


def extract_star_layer(frame):
    blurred = cv2.GaussianBlur(frame, (0, 0), STAR_BLUR_SIGMA)
    star_residual = np.maximum(frame - blurred, 0.0)
    star_gray = cv2.cvtColor(np.clip(star_residual, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    star_gray = star_gray.astype(np.float32)

    star_strength = np.clip((star_gray - STAR_THRESHOLD) / STAR_SOFTNESS, 0.0, 1.0)
    star_layer = star_residual * star_strength[..., None]

    component_mask = (star_gray > STAR_THRESHOLD).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(component_mask, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep_labels = (areas <= MAX_STAR_COMPONENT_AREA)
    keep_labels[0] = False
    filtered_mask = keep_labels[labels].astype(np.float32)

    return star_layer * filtered_mask[..., None]


first_frame = cv2.imread(files[0]).astype(np.float32)
first_gray = cv2.cvtColor(first_frame.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
first_cutoff = np.percentile(first_gray, BACKGROUND_PERCENTILE)
reference_background = compute_background_reference(first_gray, first_cutoff)

smoothed_gain = 1.0
first_star_layer = extract_star_layer(first_frame)
background_image = np.clip(first_frame - first_star_layer, 0, 255)
trail_layer = first_star_layer

target_size = (first_frame.shape[1], first_frame.shape[0])
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(output_dir, fourcc, 30, target_size)

video.write(np.clip(background_image + trail_layer, 0, 255).astype(np.uint8))

total_frames = len(files)
print(f"Processing {total_frames} frames...")

start_time = time.time()
avg_pixel_list = []
for index, file in enumerate(files[1:], start=2):
    frame_start = time.time()
    next_image = cv2.imread(file).astype(np.float32)
    next_gray = cv2.cvtColor(next_image.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray_cutoff = np.percentile(next_gray, BACKGROUND_PERCENTILE)

    gain = estimate_gain(next_gray, reference_background, gray_cutoff)
    smoothed_gain = (1.0 - GAIN_SMOOTHING) * smoothed_gain + GAIN_SMOOTHING * gain
    normalized_image = apply_background_gain(next_image, next_gray, smoothed_gain, gray_cutoff)
    current_star_layer = extract_star_layer(normalized_image)

    # Keep a stable background and only grow the star-only layer.
    trail_layer = np.maximum(trail_layer, current_star_layer)
    output_frame = np.clip(background_image + trail_layer, 0, 255)
    video.write(output_frame.astype(np.uint8))

    elapsed = time.time() - start_time
    frame_elapsed = time.time() - frame_start
    avg_per_frame = elapsed / (index - 1)
    remaining = avg_per_frame * (total_frames - index)
    avg_pixel = output_frame.mean()
    avg_pixel_list.append(avg_pixel)
    print(
        f"[{index}/{total_frames}] "
        f"{os.path.basename(file)} "
        f"frame={frame_elapsed:.2f}s "
        f"elapsed={elapsed:.1f}s "
        f"eta={remaining:.1f}s",
        flush=True,
    )

video.release()

plt.figure()
plt.plot(avg_pixel_list)
plt.xlabel("Frame")
plt.ylabel("Average Pixel Value")
plt.title("Brightness Growth Over Time")

plt.savefig('avg_pixel_plot.png', dpi=300)
plt.show()