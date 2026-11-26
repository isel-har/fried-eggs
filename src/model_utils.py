from torchvision.transforms import transforms
from torchvision.datasets import ImageFolder
import torch.nn.functional as F
from torchvision import models
from copy import deepcopy
import torch.nn as nn
import torch
from tqdm import tqdm
from torch.amp import autocast#, GradScaler
# import numpy as np


def resnet_model(channels):

    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

    if channels is not None:
        old_conv = model.conv1
        model.conv1 = nn.Conv2d(
            in_channels=channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
            bias=False
        )

    return model


def create_model(n_classes, channels=None):

    model = resnet_model(channels)

    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, n_classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model



def train(
    model,
    dataloader,
    optimizer,
    criterion,
    device
):   

    model.train()
    for inputs, labels in tqdm(dataloader, desc="Training"):

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=device.type, dtype=torch.bfloat16):
            outputs = model(inputs)
            loss = criterion(outputs, labels)


        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()


        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    return model



def early_stopping(
    model,
    dataloader,
    criterion,
    patience_counter,
    best_val_loss,
    best_weights,
    device
):
    model.eval()

    val_loss, val_total = 0.0, 0
    with torch.no_grad(), autocast(device_type=device.type, dtype=torch.bfloat16):
        pbar = tqdm(dataloader, desc="Validation", leave=False)
        for inputs, labels in pbar:
        
            outputs = model(inputs)
            loss = criterion(outputs, labels)
    
            val_loss += loss.item() * inputs.size(0)
            val_total += inputs.size(0)


    val_loss /= val_total
    print(f" validation loss : {val_loss:.3f}")
    if val_loss < best_val_loss:
        print(f"best val loss : {val_loss:.3f}, weights updated")
        best_val_loss = val_loss
        best_weights = deepcopy(model.state_dict())
        patience_counter = 0
    else:
        patience_counter += 1
    return best_val_loss, best_weights, patience_counter



def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    epochs=1,
    patience=5,
    save=True,
    model_name="resnet50.pt"
):

    best_weights, best_val_loss, patience_counter = None, float("inf"), 0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device used '{device}'")

    print(epochs)
    for e in range(epochs):
        print(f"epoch {e + 1}/{epochs}")

        train(
            model,
            train_loader,
            optimizer,
            criterion,
            device
        )

        best_val_loss, best_weights, patience_counter = early_stopping(
            model,
            val_loader,
            criterion,
            patience_counter,
            best_val_loss,
            best_weights,
            device
        )
        print(f"early stopping patience counter :{patience_counter}")
        if patience_counter >= patience:
            print("training stopped by patience counter")
            break


    model.load_state_dict(best_weights)
    if save:
        torch.save(model.state_dict(), model_name)

    return model


def predict(model, dataloader): # return value (6, 65), [[,,,,,],]

    model.eval()

    device = next(model.parameters()).device

    probs_list = []
    # preds_list = []
    with torch.no_grad():
        for samples, _ in dataloader:
            samples = samples.to(device)
            logits = model(samples)

            probs = F.softmax(logits, dim=1)
            # probs = probs.max(dim=1).values   # highest probability per sample
            # preds = logits.argmax(dim=1)      # predicted label per sample

            probs_list.extend(probs.cpu().tolist().copy())
            # preds_list.extend(preds.cpu().tolist())

    return probs_list#, preds_list


def predict_sample(model, sample):

    batched_sample = sample.unsqueeze(0)

    model.eval()
    # device = next(model.parameters()).device
    probs = None
    with torch.no_grad():

        logits = model(batched_sample)
        probs = F.softmax(logits, dim=1).numpy()

    return probs


def load_transformed_imgs(path, transform=None):

    if not transform:
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.ConvertImageDtype(torch.float32),
        ])

    imgs = ImageFolder(path, transform=transform)
    return imgs
