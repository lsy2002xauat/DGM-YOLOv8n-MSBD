# DGM-YOLOv8n-MSBD

This repository provides the source code, model configuration files, annotation format, dataset split files, and experimental settings for the manuscript:

Lightweight Fine-Grained Detection of Running Shoe Brands in Marathon Images**

## Overview

This study addresses fine-grained running shoe brand detection in marathon foot-region images.

The Marathon Shoe Brand Dataset (MSBD) contains:

- 4,664 cropped foot-region images
- 5,320 annotated shoe instances
- 10 running shoe brand categories

The proposed DGM-YOLOv8n model is based on YOLOv8n and integrates DySample, GAM, and MPDIoU to improve multi-scale feature reconstruction, discriminative feature enhancement, and bounding box localization.

## Classes

The dataset contains the following 10 classes:

0. 361
1. anta
2. lining
3. xtep
4. erke
5. nike
6. adidas
7. nb
8. saucony
9. asics

## Dataset split

- Training images: 3,264
- Validation images: 936
- Test images: 464
- Total images: 4,664
- Annotated shoe instances: 5,320

## Annotation format

Annotations follow the YOLO object detection format:

class_id x_center y_center width height

All coordinates are normalized by image width and height.

## Data availability note

Due to potential third-party copyright restrictions associated with publicly available marathon images, the complete image files are not redistributed in this repository.

This repository provides the annotation format, class list, dataset split structure, model configuration files, and experimental scripts needed to reproduce the training pipeline on permitted image data.

## Experimental settings

- Framework: Ultralytics YOLOv8
- YOLOv8 version: 8.1.113
- Input image size: 640 × 640
- Batch size: 8
- Epochs: 100
- Optimizer: SGD
- Initial learning rate: 0.01
- Momentum: 0.937
- Weight decay: 5e-4
- Random seed: 42
- GPU: NVIDIA GeForce GTX 1650 Ti, 4 GB

## Training

Run:

python scripts/train.py

## Validation

Run:

python scripts/val.py

## Prediction

Run:

python scripts/predict.py

## License

The source code is provided for academic and research use. The image data used in the study may be subject to third-party copyright restrictions and are not redistributed under this repository.