import torch
import torch.nn as nn
import torchvision.models as models
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

class UNetResNet50(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(UNetResNet50, self).__init__()
        
        # Load the pre-trained ResNet50 model from torchvision
        resnet = models.resnet50(pretrained=pretrained)
        self.num_classes = num_classes
        
        # Extract layers from ResNet50
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool).to(device)
        self.encoder1 = resnet.layer1
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4
        
        # Decoder (Upsampling)
        self.decoder4 = self.upconv_block(2048, 1024)
        self.decoder3 = self.upconv_block(1024, 512)
        self.decoder2 = self.upconv_block(512, 256)
        self.decoder1 = self.upconv_block(256, 64)
        self.decoder0 = self.upconv_block(64, 64)
        
        # Final conv layer
        self.final_conv = nn.Conv2d(64, self.num_classes, kernel_size=1)
        # Upsample layers to match the skip connection sizes
        self.upsample1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
    def upconv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(out_channels, out_channels, kernel_size=2, stride=2)
        ).to(device)
    
    def forward(self, x):
        # Encoder
        e0 = self.encoder0(x)   # Output size: 64x128x128
        e1 = self.encoder1(e0)  # Output size: 256x128x128
        e2 = self.encoder2(e1)  # Output size: 512x64x64
        e3 = self.encoder3(e2)  # Output size: 1024x32x32
        e4 = self.encoder4(e3)  # Output size: 2048x16x16
        
        # Decoder with skip connections
        d4 = self.decoder4(e4) + e3  # Output size: 1024x32x32
        d3 = self.decoder3(d4) + e2  # Output size: 512x64x64
        d2 = self.decoder2(d3) + e1  # Output size: 256x128x128
        d1 = self.decoder1(d2) + self.upsample1(e0)  # Output size: 64x128x128
        d0 = self.decoder0(d1)       # Output size: 64x256x256
        
        out = self.final_conv(d0)    # Output size: 1x256x256
        return out.to(device)