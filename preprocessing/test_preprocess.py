"""Test script for dataset preprocessing."""

from preprocessing.preprocess import prepare_cnn_dataset, prepare_mobilenet_dataset
cnn_train_dataset = prepare_cnn_dataset("train")
mobilenet_train_dataset = prepare_mobilenet_dataset("train")

for images, labels in cnn_train_dataset.take(1):
    print(f"CNN Dataset - Images shape: {images.shape}, Labels shape: {labels.shape}")

for images, labels in mobilenet_train_dataset.take(1):
    print(f"MobileNet Dataset - Images shape: {images.shape}, Labels shape: {labels.shape}")