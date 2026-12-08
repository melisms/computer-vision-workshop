# Computer Vision Workshop

**<p align="center">ROKETSAN | LEVEL UP AI Workshop</p>**

A hands-on Computer Vision project covering image processing, transfer learning-based image classification, object detection, and multi-object tracking using Python and deep learning frameworks.

## Overview

This repository contains practical implementations developed during the ROKETSAN LEVEL UP AI Workshop, exploring fundamental and advanced computer vision techniques.

The workshop focuses on three main areas:

- **Image Processing:** Image manipulation, resizing, cropping, color space conversion, normalization, and filtering using OpenCV.
- **Image Classification:** Transfer learning with MobileNetV2 to classify vehicle images into four categories.
- **Object Detection & Tracking:** Vehicle detection and multi-object tracking using YOLO11 and ByteTrack.

## Technologies & Tools






\


| Technology         | Purpose                                |
| ------------------ | -------------------------------------- |
| Python             | Main programming language              |
| OpenCV             | Image processing and manipulation      |
| NumPy              | Numerical operations and image arrays  |
| Matplotlib         | Image visualization                    |
| TensorFlow / Keras | Deep learning and image classification |
| MobileNetV2        | Transfer learning model                |
| Ultralytics YOLO11 | Object detection and tracking          |
| ByteTrack          | Multi-object tracking                  |
| Pillow             | Image handling                         |

## Project Modules

### 1. Image Processing

**File:** `preprocessing.py`

Explores fundamental image processing operations using OpenCV and NumPy.

Implemented operations:

- Loading and displaying images
- Extracting image dimensions and channels
- Resizing images to custom dimensions
- Cropping specific image regions
- Converting BGR images to RGB and grayscale
- Normalizing pixel values from 0–255 to 0–1
- Applying Gaussian Blur for image smoothing
- Saving processed images

**Output:** Processed images are saved in the `outputs/` directory.

### 2. Image Classification with Transfer Learning

**File:** `classification.py`

Implements a four-class vehicle image classification model using transfer learning with MobileNetV2 and TensorFlow/Keras.

**Classification Categories:**

- Bus
- Car
- Motorcycle
- Truck

**Implementation details:**

- MobileNetV2 pretrained on ImageNet
- Input image size: 224 × 224
- Training and validation split: 80/20
- Batch size: 16
- Training epochs: 10
- Data augmentation using random horizontal flips, rotations, and zoom
- Feature extraction using a frozen pretrained base model
- Global Average Pooling and Dropout layers
- Softmax classification output
- Model evaluation using validation accuracy

**Dataset:** [Vehicle Type Recognition – Kaggle](https://www.kaggle.com/datasets/kaggleashwin/vehicle-type-recognition)

The trained classification model is saved as `classifier.keras`.

### 3. Object Detection & Multi-Object Tracking

**File:** `detection_tracking.py`

Implements vehicle detection and tracking across sequential image frames using YOLO11 and ByteTrack.

**Implementation details:**

- YOLO11n pretrained object detection model
- Vehicle class filtering (car, motorcycle, bus, truck)
- ByteTrack tracking algorithm
- Persistent tracking IDs across frames
- Bounding box visualization
- Vehicle class labels and tracking IDs
- Detection confidence scores
- Frame numbering
- Exporting annotated frames into an MP4 video

**Output:** `vehicle_tracking.mp4`

The tracking configuration is defined in `bytetrack.yaml`.

## Repository Structure

```text
computer-vision-workshop/
│
├── Dataset/
│   └── ...                    # Vehicle classification dataset
│
├── images/
│   └── sample.jpg             # Sample image for preprocessing
│
├── outputs/
│   └── ...                    # Processed images
│
├── video_sequences/
│   └── ...                    # Sequential input frames
│
├── preprocessing.py           # Image processing operations
├── classification.py          # MobileNetV2 image classification
├── detection_tracking.py      # YOLO11 detection and tracking
├── bytetrack.yaml             # ByteTrack configuration
├── requirements.txt           # Python dependencies
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.9+
- pip
- A virtual environment
- Internet connection for downloading pretrained models and datasets

### 1. Clone the Repository

```bash
git clone https://github.com/melisms/computer-vision-workshop.git

cd computer-vision-workshop
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**macOS / Linux:**

```bash
source venv/bin/activate
```

**Windows:**

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Modules

Run each module independently.

**Image Processing**

```bash
python preprocessing.py
```

**Image Classification**

First, place the vehicle dataset inside the `Dataset/` directory, organized into class-specific subdirectories.

```text
Dataset/
├── bus/
├── car/
├── motorcycle/
└── truck/
```

Then run:

```bash
python classification.py
```

**Object Detection & Tracking**

Place sequential `.jpg` frames inside `video_sequences/`, then execute:

```bash
python detection_tracking.py
```

The generated tracking video will be saved as:

```text
vehicle_tracking.mp4
```

## Learning Outcomes

Through this workshop, I gained practical experience in:

- Understanding image representation and pixel-level operations.
- Applying image preprocessing techniques with OpenCV.
- Building image classification models using transfer learning.
- Working with pretrained convolutional neural networks.
- Preparing datasets for training and validation.
- Implementing object detection with YOLO.
- Applying multi-object tracking with ByteTrack.
- Visualizing detection results and generating annotated videos.

## Workshop

**ROKETSAN – LEVEL UP AI Workshop**

This repository documents the practical exercises and implementations developed as part of the workshop.

---

**Author:** [Melisa Muslu](https://github.com/melisms)

**GitHub Repository:** [computer-vision-workshop](https://github.com/melisms/computer-vision-workshop)
