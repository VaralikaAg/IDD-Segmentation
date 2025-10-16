import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

class UNet3ResNet50(nn.Module):
    def __init__(self, num_classes, pretrained=True):
        super(UNet3ResNet50, self).__init__()
        
        # Load the pre-trained ResNet50 model from torchvision
        resnet = models.resnet50(pretrained=pretrained)
        self.num_classes = num_classes
        
        # Extract layers from ResNet50
        self.encoder1 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool).to(device)
        self.encoder2 = resnet.layer1
        self.encoder3 = resnet.layer2
        self.encoder4 = resnet.layer3
        self.encoder5 = resnet.layer4
        
        # Decoder (Upsampling)
        # self.decoder4 = self.upconv_block(2048, 1024)
        # self.decoder3 = self.upconv_block(1024, 512)
        # self.decoder2 = self.upconv_block(512, 256)
        # self.decoder1 = self.upconv_block(256, 64)
        # self.decoder0 = self.upconv_block(64, 64)

        """ Decoder 4 """
        self.e1_d4 = self.upconv_block(64, 64)
        self.e2_d4 = self.upconv_block(256, 64)
        self.e3_d4 = self.upconv_block(512, 64)
        self.e4_d4 = self.upconv_block(1024, 64)
        self.e5_d4 = self.upconv_block(2048, 64)

        self.d4 = self.upconv_block(64*5, 64)

        """ Decoder 3 """
        self.e1_d3 = self.upconv_block(64, 64)
        self.e2_d3 = self.upconv_block(256, 64)
        self.e3_d3 = self.upconv_block(512, 64)
        self.e4_d3 = self.upconv_block(64, 64)  # basically d4
        self.e5_d3 = self.upconv_block(2048, 64)

        self.d3 = self.upconv_block(64*5, 64)

        """ Decoder 2 """
        self.e1_d2 = self.upconv_block(64, 64)
        self.e2_d2 = self.upconv_block(256, 64)
        self.e3_d2 = self.upconv_block(64, 64)
        self.e4_d2 = self.upconv_block(64, 64)
        self.e5_d2 = self.upconv_block(2048, 64)

        self.d2 = self.upconv_block(64*5, 64)

        """ Decoder 1 """
        self.e1_d1 = self.upconv_block(64, 64)
        self.e2_d1 = self.upconv_block(64, 64)
        self.e3_d1 = self.upconv_block(64, 64)
        self.e4_d1 = self.upconv_block(64, 64)
        self.e5_d1 = self.upconv_block(2048, 64)

        self.d1 = self.upconv_block(64*5, 64)
        
        # Final conv layer
        # self.final_conv = nn.Conv2d(64, 1, kernel_size=1)
        self.final_conv = nn.Conv2d(64, self.num_classes, kernel_size=3, padding=1)
        # Upsample layers to match the skip connection sizes
        # self.upsample1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
    def upconv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Encoder
        e1 = self.encoder1(x)   # Output size: 64x128x128
        e2 = self.encoder2(e1)  # Output size: 256x128x128
        e3 = self.encoder3(e2)  # Output size: 512x64x64
        e4 = self.encoder4(e3)  # Output size: 1024x32x32
        e5 = self.encoder5(e4)  # Output size: 2048x16x16
        
        # Decoder with skip connections
        # d4 = self.decoder4(e4) + e3  # Output size: 1024x32x32
        # d3 = self.decoder3(d4) + e2  # Output size: 512x64x64
        # d2 = self.decoder2(d3) + e1  # Output size: 256x128x128
        # d1 = self.decoder1(d2) + self.upsample1(e0)  # Output size: 64x128x128
        # d0 = self.decoder0(d1)       # Output size: 64x256x256
        
        # out = self.final_conv(d0)    # Output size: 1x256x256

        """ Decoder 4 """
        e1_d4 = F.max_pool2d(e1, kernel_size=4, stride=4)
        e1_d4 = self.e1_d4(e1_d4)

        e2_d4 = F.max_pool2d(e2, kernel_size=4, stride=4)
        e2_d4 = self.e2_d4(e2_d4)

        e3_d4 = F.max_pool2d(e3, kernel_size=2, stride=2)
        e3_d4 = self.e3_d4(e3_d4)

        e4_d4 = self.e4_d4(e4)

        e5_d4 = F.interpolate(e5, scale_factor=2, mode="bilinear", align_corners=True)
        e5_d4 = self.e5_d4(e5_d4)

        d4 = torch.cat([e1_d4, e2_d4, e3_d4, e4_d4, e5_d4], dim=1)
        d4 = self.d4(d4)

        """ Decoder 3 """
        e1_d3 = F.max_pool2d(e1, kernel_size=2, stride=2)
        e1_d3 = self.e1_d3(e1_d3)

        e2_d3 = F.max_pool2d(e2, kernel_size=2, stride=2)
        e2_d3 = self.e2_d3(e2_d3)

        e3_d3 = self.e3_d3(e3)

        e4_d3 = F.interpolate(d4, scale_factor=2, mode="bilinear", align_corners=True)
        e4_d3 = self.e4_d3(e4_d3)

        e5_d3 = F.interpolate(e5, scale_factor=4, mode="bilinear", align_corners=True)
        e5_d3 = self.e5_d3(e5_d3)

        d3 = torch.cat([e1_d3, e2_d3, e3_d3, e4_d3, e5_d3], dim=1)
        d3 = self.d3(d3)

        """ Decoder 2 """
        e1_d2 = self.e1_d2(e1)

        e2_d2 = self.e2_d2(e2)

        e3_d2 = F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=True)
        e3_d2 = self.e3_d2(e3_d2)

        e4_d2 = F.interpolate(d4, scale_factor=4, mode="bilinear", align_corners=True)
        e4_d2 = self.e4_d2(e4_d2)

        e5_d2 = F.interpolate(e5, scale_factor=8, mode="bilinear", align_corners=True)
        e5_d2 = self.e5_d2(e5_d2)

        d2 = torch.cat([e1_d2, e2_d2, e3_d2, e4_d2, e5_d2], dim=1)
        d2 = self.d2(d2)

        """ Decoder 1 """
        e1_d1 = self.e1_d1(e1)

        e2_d1 = F.interpolate(d2, scale_factor=1, mode="bilinear", align_corners=True)
        e2_d1 = self.e2_d1(e2_d1)

        e3_d1 = F.interpolate(d3, scale_factor=2, mode="bilinear", align_corners=True)
        e3_d1 = self.e3_d1(e3_d1)

        e4_d1 = F.interpolate(d4, scale_factor=4, mode="bilinear", align_corners=True)
        e4_d1 = self.e4_d1(e4_d1)

        e5_d1 = F.interpolate(e5, scale_factor=8, mode="bilinear", align_corners=True)
        e5_d1 = self.e5_d1(e5_d1)

        d1 = torch.cat([e1_d1, e2_d1, e3_d1, e4_d1, e5_d1], dim=1)
        d1 = self.d1(d1)

        out = self.final_conv(d1)
        out = F.interpolate(out, size=(256, 256), mode="bilinear", align_corners=True)
        return out.to(device)