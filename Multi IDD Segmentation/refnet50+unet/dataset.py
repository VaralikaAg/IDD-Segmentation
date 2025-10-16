import os
import json
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import torchvision.transforms as T
import warnings
from image_fns import label2id
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

class IDDRoadDataset(Dataset):
    def __init__(self, image_dir, json_dir, label2id, transform=None):
        self.image_dir = image_dir
        self.json_dir = json_dir
        self.transform = transform
        self.image_files = self._get_files()
        self.label2id = label2id

    def _get_files(self):
        # List all images in the image directory
        image_files = []
        for root, dirs, files in os.walk(self.image_dir):
            for file in files:
                if file.endswith('_leftImg8bit.png'):
                    image_files.append(os.path.join(root, file))
        return image_files

    def __len__(self):
        return len(self.image_files)

    def _get_json_path(self, image_path):
        json_filename = image_path.split('/')[-1].replace('_leftImg8bit.png', '_gtFine_polygons.json')
        json_path = image_path.replace('_leftImg8bit.png', '_gtFine_polygons.json').replace('leftImg8bit', 'gtFine')
        return json_path
    def _get_mask(self, json_path, image_shape):
        # Load JSON annotation file and create a mask for the "road" label
        with open(json_path) as f:
            data = json.load(f)
        
        # Create a blank mask (single channel) with the same dimensions as the image
        mask = np.zeros((image_shape[0], image_shape[1]), dtype=np.uint8)
        
        # Loop over the objects in the JSON file
        for obj in data['objects']:
            if 'polygon' in obj:
                polygon = np.array(obj['polygon'], np.int32)
                polygon = polygon.reshape((-1, 1, 2))  # Reshape for OpenCV

                label = obj['label']
                if label in self.label2id:
                    # Fill the road polygon with white (255)
                    class_id = self.label2id[label]
                    cv2.fillPoly(mask, [polygon], class_id)
                    # cv2.fillPoly(mask, [polygon], 255)
                else:
                    # Fill other polygons with black (0)
                    cv2.fillPoly(mask, [polygon], 0)

        return mask

    def __getitem__(self, idx):
        image_path = self.image_files[idx]
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        json_path = self._get_json_path(image_path)
        mask = self._get_mask(json_path, image.shape[:2])

        # Convert to PIL Image for PyTorch transforms
        # print("origin: ", mask.shape)
        image = T.functional.to_pil_image(image)
        # mask = T.functional.to_pil_image(mask)

        if self.transform:
            image = self.transform(image)  # Apply the image transform
            # image = self.transform(image)
            mask = cv2.resize(mask, (256, 256), interpolation=cv2.INTER_NEAREST)
            mask = torch.from_numpy(mask).long()
        else:
            mask = torch.from_numpy(mask).long()


        return image, mask


def get_dataloader(image_dir, json_dir, batch_size=4, shuffle=True, transform=None):
    dataset = IDDRoadDataset(image_dir, json_dir,label2id, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4)
    return dataloader
