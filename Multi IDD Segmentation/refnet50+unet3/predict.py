import argparse
import torch
import cv2
import os
import numpy as np
from torchvision import transforms
from model import UNet3ResNet50
from image_fns import get_predicted_mask, decode_segmap, id2color

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='Path to model .pth file')
    parser.add_argument('--input', required=True, help='Path to input image')
    parser.add_argument('--output', default='predict', help='Output directory to save predicted mask')
    args = parser.parse_args()

    num_classes = 16

    model = UNet3ResNet50(num_classes, pretrained=True).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))

    predicted_mask = get_predicted_mask(model, args.input, device)
    color_msk = decode_segmap(predicted_mask, id2color)

    os.makedirs(args.output, exist_ok=True)

    # Construct output filename
    input_filename = os.path.splitext(os.path.basename(args.input))[0]
    output_path = os.path.join(args.output, f"{input_filename}_mask.png")

    # Save the mask
    cv2.imwrite(output_path, cv2.cvtColor(color_msk, cv2.COLOR_RGB2BGR))
    print(f"Saved predicted mask to: {output_path}")
