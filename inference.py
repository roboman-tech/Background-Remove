import cv2
from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np

# Load the YOLO model (make sure to provide the correct path to your YOLO model file)
model = YOLO("D:\\Source\\BackgroundRemove\\model\\yoloe-26x-seg.pt")

# Load the image
image = cv2.imread("D:\\Source\\BackgroundRemove\\2.png")

# Perform inference
results = model.predict(image, conf=0.8)

# Extract the first result's masks
masks = results[0].masks.data  # This will give a list of masks (num_objects x H x W)

# Initialize the combined mask as a blank mask with the same size as the image
combined_mask = np.zeros_like(masks[0].cpu().numpy(), dtype=np.uint8)

# Combine all masks using bitwise OR
for i in range(len(masks)):
    mask = masks[i].cpu().numpy().astype(np.uint8)  # Convert to NumPy array
    combined_mask = cv2.bitwise_or(combined_mask, mask)

# Convert to binary mask (0 or 255)
combined_mask = combined_mask * 255

# Resize the combined mask to match the input image size
combined_mask = cv2.resize(combined_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

# Ensure the mask is single-channel
if len(combined_mask.shape) == 3:
    combined_mask = cv2.cvtColor(combined_mask, cv2.COLOR_BGR2GRAY)

# Apply the combined mask to the image using bitwise AND to remove the background
masked_image = cv2.bitwise_and(image, image, mask=combined_mask)

# Plot the output with masks and the original image
outimage = results[0].plot(color_mode="instance", line_width=2)

# Convert BGR image to RGB for correct display in matplotlib
masked_image_rgb = cv2.cvtColor(masked_image, cv2.COLOR_BGR2RGB)

# Display the masked image
plt.figure(figsize=(10, 10))
plt.subplot(1, 2, 1)
plt.title("Masked Image")
plt.imshow(masked_image_rgb)
plt.axis("off")

# Display the output image with bounding boxes and masks
plt.subplot(1, 2, 2)
plt.title("Detection with YOLO")
plt.imshow(outimage)
plt.axis("off")

# Show both images
plt.show()

# Optionally, save the result
cv2.imwrite("D:\\Source\\BackgroundRemove\\masked_image.png", masked_image)
cv2.imwrite("D:\\Source\\BackgroundRemove\\outimage.png", outimage)