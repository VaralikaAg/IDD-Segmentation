import json
import numpy as np
import matplotlib.pyplot as plt
import cv2
import torch
from torchvision import transforms
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

def decode_segmap(mask, id2color):
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in id2color.items():
        color_mask[mask == class_id] = color
    return color_mask


def load_actual_mask(image_path, json_path):
    """
    Load the actual mask from the JSON annotation file based on the image path.
    
    Args:
    - image_path (str): Path to the image.
    - json_path (str): Path to the JSON file.
    
    Returns:
    - np.ndarray: The mask image where road pixels are set to 255 and others remain 0.
    """
    # Load the image to get its shape
    image = cv2.imread(image_path)
    image_shape = image.shape[:2]  # Get height and width

    # Create a blank mask (all black)
    mask = np.zeros(image_shape, dtype=np.uint8)

    # Load the JSON annotation file
    with open(json_path) as f:
        data = json.load(f)

    # Loop over the objects in the JSON
    for obj in data['objects']:
        label = obj['label']
        
        # Check if the label is "road"
        if 'polygon' in obj:
            polygon = np.array(obj['polygon'], np.int32)
            polygon = polygon.reshape((-1, 1, 2))  # Reshape for OpenCV
            label = obj['label']
            if label in label2id:
                # Fill the road polygon with white (255)
                class_id = label2id[label]
                cv2.fillPoly(mask, [polygon], class_id)
                # cv2.fillPoly(mask, [polygon], 255)
            else:
                # Fill other polygons with black (0)
                cv2.fillPoly(mask, [polygon], 0)
             

    print(np.unique(mask))
    return mask


def get_predicted_mask(model, image_path, device):
    """
    Get the predicted mask from the model for a given image.

    Args:
    - model (torch.nn.Module): The trained model.
    - image_path (str): Path to the image.
    - device (torch.device): Device to run the model on (e.g., 'cuda', 'cpu', or 'mps').

    Returns:
    - np.array: Predicted class index mask as a NumPy array (H, W).
    """
    # Load and preprocess the image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_size = image.shape[:2]

    # Resize the image to match model input size (e.g., 256x256)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    image_tensor = transform(image).unsqueeze(0).to(device)

    # Predict with model
    model.eval()
    with torch.no_grad():
        output = model(image_tensor)  # (1, C, H, W)
        predicted = torch.argmax(output, dim=1)  # (1, H, W)
        predicted = predicted.cpu().numpy()[0]  # (H, W)

    # Resize back to original size
    predicted_resized = cv2.resize(predicted.astype(np.uint8), 
                                  (original_size[1], original_size[0]), 
                                  interpolation=cv2.INTER_NEAREST)
    
    return predicted_resized


def display_image_and_masks(image_path, actual_mask, predicted_mask):
    # Load and process the image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert to RGB
    # Create a figure with three subplots
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))

    # Display the original image
    ax[0].imshow(image)
    ax[0].set_title('Original Image')
    ax[0].axis('off')  # Hide axis

    # Display the actual mask
    act_mask = decode_segmap(actual_mask, id2color)
    ax[1].imshow(act_mask)
    ax[1].set_title('Actual Mask (Road)')
    ax[1].axis('off')  # Hide axis

    # Display the predicted mask
    color_msk = decode_segmap(predicted_mask, id2color)
    ax[2].imshow(color_msk)
    ax[2].set_title('Predicted Mask (Road)')
    ax[2].axis('off')  # Hide axis

    plt.tight_layout()
    plt.show()


label2id = {
    'road': 0,
    'parking': 1,
    'drivable fallback': 1,
    'sidewalk': 2,
    'non-drivable fallback': 3,
    'rail track': 3,
    'person': 4,
    'animal': 4,
    'rider': 5,
    'motorcycle': 6,
    'bicycle': 6,
    'auto rickshaw': 7,
    'car': 7,
    'truck': 8,
    'bus': 8,
    'caravan': 8,
    'trailer': 8,
    'vehicle fallback': 8,
    'curb': 9,
    'wall': 9,
    'fence': 10,
    'guard rail': 10,
    'billboard': 11,
    'traffic sign': 11,
    'traffic light': 11,
    'pole': 12,
    'pole group': 12,
    'obs-struct fallback': 12,
    'building': 13,
    'bridge': 13,
    'tunnel': 13,
    'vegetation': 14,
    'sky': 15,
    'fallback background': 15,
}

# A simple colormap: class_id → RGB
id2color = {
    0: (128, 64, 128),    # road
    1: (244, 35, 232),    # parking, drivable fallback
    2: (70, 70, 70),      # sidewalk
    3: (102, 102, 156),   # fallback areas
    4: (220, 20, 60),     # person/animal
    5: (255, 0, 0),       # rider
    6: (0, 0, 230),       # bicycle/motorcycle
    7: (0, 0, 142),       # car, auto rickshaw
    8: (0, 60, 100),      # truck, bus, trailer
    9: (153, 153, 153),   # curb, wall
    10: (190, 153, 153),  # fence, guard rail
    11: (250, 170, 30),   # signs, lights
    12: (255, 255, 0),    # pole
    13: (70, 130, 180),   # building
    14: (107, 142, 35),   # vegetation
    15: (70, 130, 180),   # sky/fallback bg
}

