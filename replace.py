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

def remove_and_replace_background(image, new_background, conf_value):
    """Remove background and replace it with a new background."""
    # Perform inference with YOLO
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

        # Create a masked image where the background is removed
        masked_image = cv2.bitwise_and(image, image, mask=combined_mask)

        # Resize the new background to match the input image size
        new_background_resized = cv2.resize(new_background, (image.shape[1], image.shape[0]))

        # Invert the combined mask (this gives us the areas where the new background will be)
        inverted_mask = cv2.bitwise_not(combined_mask)

        # Apply the inverted mask to the new background to show only the area where the background should appear
        new_background_masked = cv2.bitwise_and(new_background_resized, new_background_resized, mask=inverted_mask)

        # Combine the masked original image with the new background
        final_image = cv2.add(masked_image, new_background_masked)
        return final_image
    else:
        print("No masks found.")
        return image  # Return the original image if no masks are found

def open_image():
    """Open an image file using a file dialog"""
    filepath = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp")])
    if filepath:
        # Save the path to app.image_path
        app.image_path = filepath  # Store image path in app instance
        
        # Read the image using OpenCV
        image = cv2.imread(filepath)

        # Check if the image is loaded correctly
        if image is None:
            messagebox.showerror("Error", "Failed to load image.")
            return

        # Display input image in Tkinter window
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Convert to PIL Image to display
        img = Image.fromarray(image_rgb)
        img_resized = resize_image(img, 400, 400)
        img_resized = ImageTk.PhotoImage(img_resized)
        input_canvas.create_image(200, 200, anchor="center", image=img_resized)
        input_canvas.image = img_resized

        # Ask user to select a background image
        background_filepath = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp")])
        if background_filepath:
            new_background = cv2.imread(background_filepath)

            # Check if the new background is loaded correctly
            if new_background is None:
                messagebox.showerror("Error", "Failed to load the new background.")
                return

            # Process image to remove background and replace with new background
            final_image = remove_and_replace_background(image, new_background, conf_value)
            final_image_rgb = cv2.cvtColor(final_image, cv2.COLOR_BGR2RGB)

            # Display the final image with new background
            final_img = Image.fromarray(final_image_rgb)
            final_img_resized = resize_image(final_img, 400, 400)
            final_img_resized = ImageTk.PhotoImage(final_img_resized)
            output_canvas.create_image(200, 200, anchor="center", image=final_img_resized)
            output_canvas.image = final_img_resized

            save_button.config(state=tk.NORMAL)  # Enable the save button once image is loaded

def save_image():
    """Save the background-removed image with the new background"""
    if hasattr(app, 'image_path'):
        image = cv2.imread(app.image_path)
        if image is None:
            messagebox.showerror("Error", "Failed to load the image for saving.")
            return

        # Get the new background (you would need to store it as well like image_path)
        new_background = cv2.imread("path_to_new_background_image.jpg")  # Replace with the actual background image path

        final_image = remove_and_replace_background(image, new_background, conf_value)

        output_image_path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG files", "*.png")])

        if output_image_path:
            # Save the background-removed image
            cv2.imwrite(output_image_path, final_image)
            messagebox.showinfo("Success", "Background replaced and image saved successfully!")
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