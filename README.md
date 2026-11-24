EXO-Net-WO is a deep learning framework for histopathological image classification that integrates convolutional neural network (CNN)-based feature extraction, visual explainability, heatmap-based segmentation, and evolutionary hyperparameter optimization.

The framework uses a MobileNetV3-based architecture for image classification and Gradient-weighted Class Activation Mapping (Grad-CAM) to generate class-specific visual explanations. The generated activation maps are processed to obtain binary explanation masks and high-activation seed regions.

The Walrus Optimization Algorithm (WO) is incorporated to optimize selected model hyperparameters using explanation-localization performance.

The framework is intended for research and experimental evaluation in computational pathology.

Key Features

Deep Learning Architecture: MobileNetV3-based feature extraction with additional convolutional blocks and a task-specific classification head.

Image Classification: Binary histopathological image classification.

Explainable AI: Grad-CAM-based class-specific visual explanations.

Heatmap Processing: Activation normalization, Gaussian smoothing, thresholding, morphological processing, and connected-component analysis.

Explanation Segmentation: Generation of binary explanation masks and high-activation seed regions.

Hyperparameter Optimization: Walrus Optimization Algorithm for searching selected model hyperparameters.

Performance Evaluation: Classification and explanation-localization metrics.

Modular Implementation: Separate modules for models, training, explainability, segmentation, optimization, and evaluation.

Framework Architecture

The framework consists of the following major stages:

Input Data Preparation: Histopathological images and corresponding binary labels are prepared using a CSV-based data manifest.

Feature Extraction and Classification: MobileNetV3-based LEX-Net extracts image features and generates classification predictions.

Explainability: Grad-CAM generates class-specific activation maps.

Heatmap Processing: Activation maps undergo normalization, smoothing, thresholding, and morphological refinement.

Explanation Mask Generation: Binary explanation masks and high-activation seed regions are generated.

Optimization: The Walrus Optimization Algorithm searches for suitable model hyperparameters using explanation-localization metrics.

Evaluation: Classification and explanation performance are assessed using quantitative metrics.

Model Architecture

The classification component uses a MobileNetV3-based feature extraction backbone.

The reconstructed implementation includes:

MobileNetV3-Large feature extraction.

Selected bottleneck feature layers.

Two additional convolutional blocks.

Batch normalization and ReLU activation.

A 512-unit task-specific classification head.

Global average pooling.

Dropout and binary classification output.

The input images are represented in RGB format and resized to 224 × 224 pixels.

Explainability and Heatmap Processing

Grad-CAM is used to generate class-specific activation maps that highlight image regions contributing to the model's predictions.

The heatmap-processing pipeline includes:

Robust percentile normalization.

Gaussian smoothing.

Multi-Otsu thresholding.

Connected-component analysis.

Morphological closing and opening.

Contour extraction and refinement.

Hole filling and binary mask generation.

High-activation seed-region identification.

The resulting masks provide a spatial representation of the regions highlighted by the model.



Project Structure

LEXO-Net-WO/
│
├── Data.ipynb
├── README.md
├── requirements.txt
├── main.py
│
└── lexonet/
    ├── __init__.py
    │
    ├── config/
    │   ├── __init__.py
    │   └── settings.py
    │
    ├── data/
    │   ├── __init__.py
    │   └── dataset.py
    │
    ├── models/
    │   ├── __init__.py
    │   └── lexnet.py
    │
    ├── training/
    │   ├── __init__.py
    │   └── engine.py
    │
    ├── explainability/
    │   ├── __init__.py
    │   └── gradcam.py
    │
    ├── segmentation/
    │   ├── __init__.py
    │   └── heatmap_masks.py
    │
    ├── optimization/
    │   ├── __init__.py
    │   └── walrus.py
    │
    ├── evaluation/
    │   ├── __init__.py
    │   └── metrics.py
    │
    ├── pipeline/
    │   ├── __init__.py
    │   └── workflows.py
    │
    └── utils/
        ├── __init__.py
        └── io.py
