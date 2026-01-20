# 🏭 Industrial Anomaly Detection & Clustering

> **Project Context:** Automated quality control system to detect anomalies on a production line using Computer Vision.
> **Format:** 5-Day Intensive Sprint | Team of 4 Students (Autumn AI School)
> **Role:** AI Engineer

## 📌 Project Overview
The goal of this project was to automate the detection of manufacturing defects in a short timeframe. We approached this with two complementary strategies:
1.  **Supervised Learning:** Detection of specific known defects (stops, blue ribbons, post-its) using **YOLOv11**.
2.  **Unsupervised Learning:** Clustering of images to identify unknown anomalies using **ResNet50** and **K-Means/DBSCAN**.

## 🛠️ Technologies
* **Deep Learning:** YOLOv11n, ResNet50 (Transfer Learning), TensorFlow/Keras.
* **Clustering:** K-Means, DBSCAN, HDBSCAN.
* **Preprocessing:** OpenCV (Resizing, Black image filtering).
* **Viz:** Matplotlib, Seaborn (Confusion Matrices).

## 🚀 Key Features & Results

### 1. Object Detection (YOLOv11)
We trained a YOLOv11n model to classify images into 4 categories: *Normal Operation, Stop, Yellow Post-it, Blue Ribbon*.

* **Performance:** Achieved **99.7% Accuracy** on Validation Set 2.
* **Challenges:** Encountered overfitting on Set 1 & 3 due to data distribution differences.
* **Improvements:** Implemented data augmentation and tested varying confidence thresholds (conf/iou).

### 2. Image Clustering (Unsupervised)
To handle *unknown* defects, we built a feature extraction pipeline:
1.  **Feature Extraction:** Used **ResNet50** (pre-trained on ImageNet) to convert images into feature vectors (removing the classification head).
2.  **Dimensionality Reduction:** Applied **PCA** to visualize clusters.
3.  **Clustering:** Compared **K-Means** (fixed clusters) vs **DBSCAN/HDBSCAN** (density-based).

