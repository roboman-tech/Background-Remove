import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO model
model = YOLO('D:\\Source\\BackgroundRemove\\model\\yolo26n-seg.pt')  # replace with your YOLO model path

# Default confidence value
conf_value = 0.8

def remove_background(image, conf_value):
    """Remove background using YOLO26 segmentation masks"""
    results = model.predict(image, conf=conf_value)

    # Get the segmentation masks for the detected objects
    masks = results[0].masks.data  # Access masks for each detected object
    if masks is not None:
        # Initialize the combined mask as an empty mask
        combined_mask = np.zeros_like(masks[0].cpu().numpy(), dtype=np.uint8)
        
        # Combine all masks using bitwise OR
        for i in range(len(masks)):
            mask = masks[i].cpu().numpy().astype(np.uint8)  # Convert mask to NumPy array
            combined_mask = cv2.bitwise_or(combined_mask, mask)

        # Convert to binary mask (0 or 255)
        combined_mask = combined_mask * 255

        # Resize the mask to match the input image size
        combined_mask = cv2.resize(combined_mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)

        # Ensure the mask is single-channel
        if len(combined_mask.shape) == 3:
            combined_mask = cv2.cvtColor(combined_mask, cv2.COLOR_BGR2GRAY)

        # Apply the combined mask to the image using bitwise AND to remove the background
        masked_image = cv2.bitwise_and(image, image, mask=combined_mask)
        return masked_image
    else:
        print("No masks found.")
        return image  # Return the original image if no masks are found

def open_image():
    """Open an image file using a file dialog"""
    filepath = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp")])
    if filepath:
        # Read the image using OpenCV
        image = cv2.imread(filepath)

        # Convert BGR image to RGB for displaying in Tkinter
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Display input image in Tkinter window
        img = Image.fromarray(image_rgb)

        # Resize image to fit within the fixed display area, maintaining the aspect ratio
        img_resized = resize_image(img, 400, 400)
        img_resized = ImageTk.PhotoImage(img_resized)
        input_canvas.create_image(200, 200, anchor="center", image=img_resized)  # Center image on canvas
        input_canvas.image = img_resized  # Keep reference to avoid garbage collection

        # Process image to remove background
        masked_image = remove_background(image, conf_value)
        masked_image_rgb = cv2.cvtColor(masked_image, cv2.COLOR_BGR2RGB)

        # Display the masked image in Tkinter window
        masked_img = Image.fromarray(masked_image_rgb)
        masked_img_resized = resize_image(masked_img, 400, 400)
        masked_img_resized = ImageTk.PhotoImage(masked_img_resized)
        output_canvas.create_image(200, 200, anchor="center", image=masked_img_resized)  # Center image on canvas
        output_canvas.image = masked_img_resized  # Keep reference to avoid garbage collection

        save_button.config(state=tk.NORMAL)  # Enable the save button once image is loaded

def save_image():
    """Save the background-removed image"""
    if hasattr(app, 'image_path'):
        image = cv2.imread(app.image_path)
        masked_image = remove_background(image, conf_value)

        output_image_path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG files", "*.png")])
        
        if output_image_path:
            # Save the background removed image
            cv2.imwrite(output_image_path, masked_image)
            messagebox.showinfo("Success", "Background removed and image saved successfully!")
    else:
        messagebox.showwarning("No Image", "Please load an image first.")

def update_conf(value):
    """Update the confidence value from the slider"""
    global conf_value
    conf_value = float(value)
    conf_label.config(text=f"Confidence: {conf_value:.2f}")  # Update the label with the new value

def resize_image(image, max_width, max_height):
    """Resize image while maintaining aspect ratio"""
    width, height = image.size
    aspect_ratio = width / height

    if width > height:
        new_width = min(width, max_width)
        new_height = int(new_width / aspect_ratio)
    else:
        new_height = min(height, max_height)
        new_width = int(new_height * aspect_ratio)

    resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    return resized_image

# Set up the main Tkinter window with custom styles
app = tk.Tk()
app.title("Background Removal using YOLO26")

# Set window size
app.geometry("1000x700")

# Set background color and padding
app.config(bg="#2C3E50")

# Create a title label
title_label = tk.Label(app, text="Background Removal Tool", font=("Helvetica", 20, "bold"), bg="#2C3E50", fg="#ECF0F1")
title_label.pack(pady=20)

# Load button with custom styling
load_button = tk.Button(app, text="Open Image", command=open_image, font=("Helvetica", 12), bg="#2980B9", fg="white", relief="flat", padx=10, pady=5)
load_button.pack(pady=10)

# Confidence control slider
conf_label = tk.Label(app, text="Confidence: 0.80", font=("Helvetica", 12), bg="#2C3E50", fg="#ECF0F1")
conf_label.pack(pady=10)

confidence_slider = tk.Scale(app, from_=0.1, to=1.0, resolution=0.01, orient="horizontal", command=update_conf, length=400)
confidence_slider.set(0.8)  # Set default value
confidence_slider.pack(pady=10)

# Create a frame to hold the input and output canvases side by side
frame = tk.Frame(app, bg="#2C3E50")
frame.pack(pady=20)

# Input image display area with Canvas (left side)
input_canvas = tk.Canvas(frame, bg="white", width=400, height=400)
input_canvas.pack(side="left", padx=20)

# Output image display area with Canvas (right side)
output_canvas = tk.Canvas(frame, bg="white", width=400, height=400)
output_canvas.pack(side="left")

# Save button with custom styling
save_button = tk.Button(app, text="Save Image", command=save_image, font=("Helvetica", 12), bg="#27AE60", fg="white", relief="flat", padx=10, pady=5, state=tk.DISABLED)
save_button.pack(pady=10)

# Start the Tkinter event loop
app.mainloop()