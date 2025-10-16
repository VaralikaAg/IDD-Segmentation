from tqdm import tqdm
import torch
import torch.nn as nn
import torchvision.transforms as T
import torch.optim as optim
import warnings
import argparse
warnings.filterwarnings('ignore')

from model import UNet3ResNet50
from dataset import get_dataloader
from metrics import iou_metric, dice_metric

def train(model, train_loader, val_loader, epochs=25, patience=5):
    train_losses = []
    val_losses = []
    iou_scores = []
    dice_scores = []
    best_val_loss = float('inf')
    early_stop_counter = 0

    for epoch in range(epochs):
        epoch_loss = 0
        val_loss = 0
        iou_score = 0
        dice_score = 0
        
        # Training phase
        model.train()
        with tqdm(total=len(train_loader), desc=f'Epoch {epoch+1}/{epochs}', unit='batch') as pbar:
            for images, masks in train_loader:
                images = images.to(device)
                masks = masks.to(device)
                model = model.to(device)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = loss_fn(outputs, masks.float())
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                pbar.set_postfix(loss=loss.item())
                pbar.update(1)

        # Validation phase
        model.eval()
        with tqdm(total=len(val_loader), desc=f'Epoch {epoch+1}/{epochs}', unit='batch') as pbar:
            with torch.no_grad():
                for val_images, val_masks in val_loader:
                    val_images = val_images.to(device)
                    val_masks = val_masks.to(device)
                    model = model.to(device)
                    
                    val_outputs = model(val_images)
                    val_loss += loss_fn(val_outputs, val_masks.float()).item()
                    
                    val_outputs_np = val_outputs.detach().cpu().numpy()
                    val_masks_np = val_masks.cpu().numpy()
                    
                    iou_score += iou_metric(val_masks_np, val_outputs_np)
                    dice_score += dice_metric(val_masks_np, val_outputs_np)
                    pbar.update(1)

        avg_train_loss = epoch_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_iou = iou_score / len(val_loader)
        avg_dice = dice_score / len(val_loader)

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        iou_scores.append(avg_iou)
        dice_scores.append(avg_dice)

        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}, IoU: {avg_iou:.4f}, Dice: {avg_dice:.4f}")

        # Early stopping check
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            early_stop_counter = 0  # Reset counter when validation loss improves
            torch.save(model.state_dict(), 'best_model.pth')  # Save the best model
        else:
            early_stop_counter += 1

        if early_stop_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    return train_losses, val_losses, iou_scores, dice_scores


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--train_img_dir', type=str, default="IDD_Segmentation/leftImg8bit/train", help='Path to training images')
    parser.add_argument('--train_json_dir', type=str, default="IDD_Segmentation/gtFine/train", help='Path to training annotations')
    parser.add_argument('--val_img_dir', type=str, default="IDD_Segmentation/leftImg8bit/val", help='Path to validation images')
    parser.add_argument('--val_json_dir', type=str, default="IDD_Segmentation/gtFine/val", help='Path to validation annotations')
    parser.add_argument('--batch_size', type=int, default=8, help='Batch size')
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs')
    parser.add_argument('--patience', type=int, default=5, help='Patience for early stopping')
    args = parser.parse_args()

    # transforms an image to 256*256 in Dataset
    transform=T.Compose([
        T.Resize((256, 256)),            # Resize to 256 x 256
        T.ToTensor(),                    # Convert to Tensor
    ])
    
    train_loader = get_dataloader(args.train_img_dir, args.train_json_dir, batch_size=args.batch_size, transform=transform)
    val_loader = get_dataloader(args.val_img_dir, args.val_json_dir, batch_size=args.batch_size, transform=transform)

    device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    model = UNet3ResNet50(pretrained=True).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    train_losses, val_losses, iou_scores, dice_scores = train(model, train_loader, val_loader, epochs=args.epochs, patience=args.patience)

    torch.save(model.state_dict(),"final_model.pth")

