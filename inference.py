import cv2
from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np

# Load a model
model = YOLO("D:\\Source\\BackgroundRemove\\model\\yolo26n-seg.pt")  # load an official model
image = cv2.imread("D:\\Source\\BackgroundRemove\\2.png")

results = model.predict(image, conf = 0.8)  # predict on an image

# Access the results
#for result in results:
#    xy = result.masks.xy  # mask in polygon format
#    xyn = result.masks.xyn  # normalized
#    masks = result.masks.data  # mask in matrix format (num_objects x H x W)



mask = results[0].masks.data[0].cpu().numpy().astype(np.uint8)
combined_mask = np.zeros_like(mask)

for i in range(len(results[0].masks.data)):
    combined_mask = cv2.bitwise_or(combined_mask, results[0].masks.data[i].cpu().numpy().astype(np.uint8))
    
mask_binary = combined_mask * 255  # Convert to binary mask
mask_binary = cv2.resize(mask_binary, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

if len(mask_binary.shape) == 3:
        mask_binary = cv2.cvtColor(mask_binary, cv2.COLOR_BGR2GRAY)

masked_image = cv2.bitwise_and(image, image, mask=mask_binary)

outimage = results[0].plot(color_mode = "instance", line_width = 2)
plt.imshow(masked_image)
plt.show()
#cv2.imshow(outimage)
#cv2.imwrite("D:\\Source\\BackgroundRemove\\out2.png", outimage)
#cv2.waitKey(1)

