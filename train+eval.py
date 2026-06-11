
#Check for GPU
import torch


print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

#installing dependencies
!pip install -q transformers datasets accelerate torch torchvision

from google.colab import files

uploaded = files.upload()

!unzip -q "/content/archive (2).zip" -d /content/data

from datasets import load_dataset

dataset = load_dataset(
    "imagefolder",
    data_dir="/content/data/India_Famous_Person_Dataset"
)

dataset

dataset = dataset["train"].train_test_split(
    test_size=0.2,
    seed=42
)

train_ds = dataset["train"]
val_ds = dataset["test"]

print(train_ds)
print(val_ds)

from transformers import ViTImageProcessor
from transformers import ViTForImageClassification

processor = ViTImageProcessor.from_pretrained(
    "google/vit-base-patch16-224"
)

labels = train_ds.features["label"].names

model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224",
    num_labels=len(labels),
    ignore_mismatched_sizes=True
)

import os

print(os.path.exists("/content/small_dataset"))

if os.path.exists("/content/small_dataset"):
    print(os.listdir("/content/small_dataset")[:10])



!find /content/small_dataset | head -30

!find /content/data -maxdepth 4 -type d | head -50

import os
import shutil
import random

SOURCE = "/content/data/India_Famous_Person_Dataset"
TARGET = "/content/small_dataset"

MAX_CLASSES = 50
MAX_IMAGES_PER_CLASS = 20

if os.path.exists(TARGET):
    shutil.rmtree(TARGET)

os.makedirs(TARGET)

all_people = []

for gender in ["male", "female"]:
    gender_path = os.path.join(SOURCE, gender)

    if not os.path.exists(gender_path):
        continue

    for person in os.listdir(gender_path):
        person_path = os.path.join(gender_path, person)

        if os.path.isdir(person_path):

            images = [
                f for f in os.listdir(person_path)
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
            ]

            all_people.append(
                (person, person_path, len(images))
            )

# Sort by number of images
all_people.sort(key=lambda x: x[2], reverse=True)

# Keep top 50 celebrities
selected_people = all_people[:MAX_CLASSES]

for person, person_path, count in selected_people:

    target_person = os.path.join(TARGET, person)
    os.makedirs(target_person, exist_ok=True)

    images = [
        f for f in os.listdir(person_path)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
    ]

    selected_images = random.sample(
        images,
        min(MAX_IMAGES_PER_CLASS, len(images))
    )

    for img in selected_images:
        shutil.copy(
            os.path.join(person_path, img),
            os.path.join(target_person, img)
        )

print("Dataset created successfully!")
print("Classes:", len(selected_people))

from datasets import load_dataset

dataset = load_dataset(
    "imagefolder",
    data_dir="/content/small_dataset"
)

!find /content -type d | grep "India"

!ls /content

!find /content/small_dataset -maxdepth 2 -type d | head -20

print(len(dataset["train"].features["label"].names))

print(dataset["train"].features["label"].names[:10])

print(len(dataset["train"]))

from datasets import load_dataset
#LOAD SMALLER DATASET
dataset = load_dataset(
    "imagefolder",
    data_dir="/content/small_dataset"
)

print(dataset)

dataset = dataset["train"].train_test_split(
    test_size=0.2,
    seed=42
)

train_ds = dataset["train"]
val_ds = dataset["test"]

print("Training images:", len(train_ds))
print("Validation images:", len(val_ds))

from transformers import ViTImageProcessor

processor = ViTImageProcessor.from_pretrained(
    "google/vit-base-patch16-224"
)

def transform(example):
    example["pixel_values"] = processor(
        example["image"],#PIL ko tensor mai convert
        return_tensors="pt"
    )["pixel_values"][0]

    return example

train_ds = train_ds.map(transform)#transform all train dataset
val_ds = val_ds.map(transform)#transform all the test dataset

from transformers import DefaultDataCollator

data_collator = DefaultDataCollator()

from transformers import ViTForImageClassification

labels = dataset["train"].features["label"].names

model = ViTForImageClassification.from_pretrained(
    "google/vit-base-patch16-224",
    num_labels=len(labels),
    ignore_mismatched_sizes=True
)

print("Number of classes:", len(labels))

from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./vit_results",

    num_train_epochs=10,

    per_device_train_batch_size=4,

    learning_rate=2e-5,

    save_strategy="epoch",

    fp16=True,

    logging_steps=10
)

!pip install -q evaluate

import evaluate
import numpy as np

accuracy = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    return accuracy.compute(
        predictions=predictions,
        references=labels
    )

from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
)

train_ds.reset_format()

train_ds.reset_format()
val_ds.reset_format()

print(train_ds.format)
print(val_ds.format)

trainer.train()

print(len(val_ds))

#EVALUATE MODEL MANNUALLY
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model.to(device)
model.eval()

correct = 0
total = 0

for sample in val_ds:

    pixel_values = processor(
        sample["image"],
        return_tensors="pt"
    )["pixel_values"].to(device)

    label = sample["label"]

    with torch.no_grad():
        outputs = model(pixel_values)

    pred = outputs.logits.argmax(-1).item()

    if pred == label:
        correct += 1

    total += 1

accuracy = 100 * correct / total

print(f"Correct: {correct}")
print(f"Total: {total}")
print(f"Accuracy: {accuracy:.2f}%")

model.save_pretrained(
    "/content/vit_celeb_model",
    safe_serialization=False
)

processor.save_pretrained(
    "/content/vit_celeb_model"
)

#TOP 5 accuracy
correct_top5 = 0
total = 0

for sample in val_ds:

    pixel_values = processor(
        sample["image"],
        return_tensors="pt"
    )["pixel_values"].to(device)

    label = sample["label"]

    with torch.no_grad():
        outputs = model(pixel_values)

    top5 = outputs.logits.topk(5).indices.squeeze().cpu().numpy()

    if label in top5:
        correct_top5 += 1

    total += 1

print(f"Top-5 Accuracy: {100*correct_top5/total:.2f}%")









