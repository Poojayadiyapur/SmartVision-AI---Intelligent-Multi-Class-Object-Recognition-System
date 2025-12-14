# SmartVision-AI---Intelligent-Multi-Class-Object-Recognition-System
from datasets import load_dataset
import os
from PIL import Image

dataset = load_dataset(
    "detection-datasets/coco",
    split="train",
    streaming=True
)

TARGET_CLASSES = [
    "person","car","truck","bus","motorcycle","bicycle","airplane",
    "traffic light","stop sign","bench",
    "dog","cat","horse","bird","cow","elephant",
    "bottle","cup","bowl","pizza","cake",
    "chair","couch","bed","potted plant"
]

os.makedirs("data/raw", exist_ok=True)
count = {c:0 for c in TARGET_CLASSES}

for sample in dataset:
    for ann in sample["annotations"]:
        label = ann["category_name"]
        if label in TARGET_CLASSES and count[label] < 100:
            img = Image.open(sample["image"].filename).convert("RGB")
            img.save(f"data/raw/{label}_{count[label]}.jpg")
            count[label] += 1
    if all(v == 100 for v in count.values()):
        break



import torch.nn as nn
from torchvision import models

def build_resnet50(num_classes=25):
    model = models.resnet50(weights="IMAGENET1K_V1")
    for param in model.parameters():
        param.requires_grad = False

    model.fc = nn.Sequential(
        nn.Linear(2048, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, num_classes)
    )
    return model


import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from models.resnet50 import build_resnet50

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor()
])

train_ds = datasets.ImageFolder("data/classification/train", transform)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)

model = build_resnet50()
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=1e-4)

for epoch in range(10):
    model.train()
    for x,y in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch} Loss {loss.item():.4f}")

torch.save(model.state_dict(), "models/resnet50.pth")


from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="data/detection/data.yaml",
    epochs=50,
    imgsz=640,
    batch=16
)


from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train/weights/best.pt")
img = cv2.imread("test.jpg")

results = model(img)
results[0].show()


from ultralytics import YOLO
import cv2

model = YOLO("runs/detect/train/weights/best.pt")
img = cv2.imread("test.jpg")

results = model(img)
results[0].show()


import streamlit as st
from ultralytics import YOLO
from PIL import Image

st.title("SmartVision AI")

model = YOLO("yolov8n.pt")

uploaded = st.file_uploader("Upload Image")
if uploaded:
    img = Image.open(uploaded)
    results = model(img)
    st.image(results[0].plot())


