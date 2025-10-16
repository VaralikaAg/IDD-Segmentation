import argparse
import torch
import cv2
import os
import numpy as np
from torchvision import transforms
from model import UNet3ResNet50

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

def get_predicted_mask(model_path, image_path, device):
    model = UNet3ResNet50(pretrained=True).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    
    # Load and preprocess the image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert to RGB
    original_size = image.shape[:2]  # Store original size for resizing the mask back

    # Resize the image to match model input size (assuming 256x256)
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    image_tensor = transform(image).unsqueeze(0).to(device)  # Add batch dimension and move to device

    # Set model to evaluation mode and get the predicted mask
    model.eval()
    with torch.no_grad():
        output = model(image_tensor)

    # Convert the predicted mask to binary format (threshold at 0.5)
    predicted_mask = output.squeeze(0).cpu().numpy()  # Remove batch dimension
    predicted_mask = (predicted_mask > 0.5).astype(np.uint8)  # Threshold the output

    # Resize the mask back to the original image size
    predicted_mask_resized = cv2.resize(predicted_mask[0], (original_size[1], original_size[0]))

    return predicted_mask_resized


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to model .pth file')
    parser.add_argument('--input', required=True, help='Path to input image')
    parser.add_argument('--output', default='predict', help='Output directory to save predicted mask')
    args = parser.parse_args()

    predicted_mask = get_predicted_mask(args.model, args.input, device)

    os.makedirs(args.output, exist_ok=True)

    # Construct output filename
    input_filename = os.path.splitext(os.path.basename(args.input))[0]
    output_path = os.path.join(args.output, f"{input_filename}_mask.png")

    # Save the mask
    cv2.imwrite(output_path, predicted_mask * 255)
    print(f"Saved predicted mask to: {output_path}")
