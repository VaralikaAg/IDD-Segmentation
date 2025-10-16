
# Segmentation on IDD Dataset using UNet Variants

This project performs a comparative analysis of three deep learning models for **road scene segmentation** using the **IDD (India Driving Dataset)**. The models are evaluated on both **binary** and **multi-class segmentation** tasks.

---

## Objective

To evaluate and compare three popular semantic segmentation models:

1. **UNet** with ResNet-50 backbone
2. **UNet3+** with ResNet-50 backbone
3. **UNet3+** with EfficientNetV2 backbone

...on both binary and multi-class segmentation of Indian road scenes.

---

## Dataset: [IDD Segmentation Dataset](https://idd.insaan.iiit.ac.in/)

- A diverse dataset captured from Indian roads.
- Contains 34 fine-grained classes, mapped to 16 main classes for this work.
- Segmentation masks are used in both binary (road vs background) and multi-class setups.

---

## Models & Architectures

### UNet + ResNet50

![UNet](./images/unet.png)

- Encoder: Pre-trained **ResNet-50**
![](./images/resnet50.png)
- Decoder: Symmetric expanding path with skip connections
- Good for binary tasks, fast to train.

---

### UNet3+ + ResNet50

![UNet3+](./images/unet3+.png)

- Enhanced skip connections using full-scale feature fusion
- Deeper decoder that aggregates multi-level context
- Performs better on complex boundaries and fine classes

---

### UNet3+ + EfficientNetV2

- Combines UNet3+ decoding with **EfficientNetV2** encoder
- Better efficiency and accuracy
- Lower latency on edge devices

---

## Quantitative Results

### Binary Segmentation

![](./images/bin_results.jpg)

---

### Multi-class Segmentation

![](./images/multi_results.jpg)

---

## Evaluation Metrics

- **IoU (Intersection over Union)**: Measures pixel-wise agreement.
- **Dice Coefficient**: Another overlap metric, especially useful for class imbalance.
- **Throughput**: How many images per second can be processed.
- **Latency**: Time taken per image.
- **Model Size**: Exported model size in MB.

---
