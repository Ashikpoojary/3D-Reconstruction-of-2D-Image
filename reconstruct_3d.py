import requests
import torch
import numpy as np
from PIL import Image
from transformers import DPTForDepthEstimation, DPTFeatureExtractor
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

#Flower image
#IMAGE_URL = 'https://tse3.mm.bing.net/th/id/OIP.E3UNwm389l_qdOdJ6zbhCAHaE8?rs=1&pid=ImgDetMain&o=7&rm=3'
#Sofa Image
IMAGE_URL = 'https://th.bing.com/th/id/R.b164d6d70d08a8042c54fa4e009c9f10?rik=2drce4QPlm7usA&riu=http%3a%2f%2fwww.pngall.com%2fwp-content%2fuploads%2f2016%2f04%2fSofa-High-Quality-PNG.png&ehk=wppyjiepPPiMRziOuG6ITPgpqbACmrBwvCcH2K5Vw3k%3d&risl=&pid=ImgRaw&r=0'

MODEL_NAME = 'Intel/dpt-large' # Model for depth estimation

def load_model():
    """
    Loads the DPT model and feature extractor from Hugging Face.
    """
    print("Loading AI model and feature extractor...")
    try:
        model = DPTForDepthEstimation.from_pretrained(MODEL_NAME)
        feature_extractor = DPTFeatureExtractor.from_pretrained(MODEL_NAME)
        print("Model loaded successfully.")
        return model, feature_extractor
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please ensure you have an active internet connection and the required libraries are installed.")
        return None, None

def process_image(url, feature_extractor):
    """
    Downloads an image from a URL, opens it, and prepares it for the model.
    """
    print(f"Processing image from: {url}")
    try:
        if url.startswith('file:///'):
            image = Image.open(url[7:]).convert("RGB")
        else:
            response = requests.get(url, stream=True)
            response.raise_for_status() # Raise an exception for bad status codes
            image = Image.open(response.raw).convert("RGB")

        inputs = feature_extractor(images=image, return_tensors="pt")
        print("Image processed successfully.")
        return image, inputs
    except Exception as e:
        print(f"Error processing image: {e}")
        return None, None

def predict_depth(model, inputs, original_size):
    """
    Performs depth estimation on the processed image.
    """
    print("Predicting depth map...")
    with torch.no_grad():
        outputs = model(**inputs)
        predicted_depth = outputs.predicted_depth

    # Interpolate to original size for a detailed surface
    prediction = torch.nn.functional.interpolate(
        predicted_depth.unsqueeze(1),
        size=original_size[::-1],
        mode="bicubic",
        align_corners=False,
    )
    
    output = prediction.squeeze().cpu().numpy()
    print("Depth map predicted successfully.")
    return output

def visualize_as_surface(image, depth_map):
    """
    Visualizes the image and depth map as a 3D surface plot.
    """
    print("Creating 3D surface visualization...")
    
    # --- Prepare Data for Surface Plot ---
    width, height = image.size
    
    # Downsample for performance. A high-res surface plot can be slow.
    # We reduce the dimensions of the image and depth map.
    max_dim = 256
    scale = max_dim / max(width, height)
    new_width, new_height = int(width * scale), int(height * scale)
    
    image_resized = image.resize((new_width, new_height))
    # Convert PIL Image to a NumPy array for depth map resizing
    depth_map_resized = np.array(Image.fromarray(depth_map).resize((new_width, new_height)))
    
    # Normalize image colors for matplotlib
    colors = np.array(image_resized) / 255.0
    
    # Create X, Y coordinate grids
    x = np.arange(new_width)
    y = np.arange(new_height)
    X, Y = np.meshgrid(x, y)
    
    # Use the negative depth map for the Z axis to create the 3D effect.
    # Closer objects (smaller depth values) will have a higher Z value.
    Z = -depth_map_resized
    
    # --- Create the Plot ---
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # The key function: plot_surface
    # We use stride to further downsample the plot for responsiveness.
    ax.plot_surface(X, Y, Z, rstride=2, cstride=2, facecolors=colors, shade=False)
    
    # --- Formatting the Plot ---
    ax.set_title("3D Surface Reconstruction", fontsize=20)
    
    # Set a more intuitive viewing angle
    ax.view_init(elev=60, azim=-45)
    
    # To make it look more like a solid object, we can hide the grid lines
    # and axes planes to focus on the textured surface.
    # Set pane color to transparent
    ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 0.0))
    # Hide grid lines
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    
    # Set aspect ratio to be more natural
    ax.set_box_aspect([new_width, new_height, new_height * 0.5])

    print("Displaying plot. You can rotate and zoom in the new window.")
    plt.show()


def main():
    """
    Main function to run the entire 3D reconstruction pipeline.
    """
    model, feature_extractor = load_model()
    if not model:
        return

    original_image, inputs = process_image(IMAGE_URL, feature_extractor)
    if not original_image:
        return

    depth_map = predict_depth(model, inputs, original_image.size)
    visualize_as_surface(original_image, depth_map)


if __name__ == "__main__":
    main()


