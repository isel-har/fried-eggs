from src.model_utils import (
    create_model,
    train_model
)

from src.dataloader import FusionDataset
from torchvision.transforms import transforms#, Compose
from torch.utils.data import DataLoader
from torchvision.transforms import v2
import torch.optim as optim
import torch.nn as nn
import torch

import argparse
import os


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        "-src",
        type=str,
        default="data/crop/",
        help="train source",
    )

    parser.add_argument(
        "--batch_size",
        "-b",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--epochs",
        "-e",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--learning_rate",
        "-lr",
        type=float,
        choices=(0.01, 0.001, 0.0001),
        default=0.001
    )

    parser.add_argument(
        "--patience",
        "-p",
        type=int,
        default=10
    )

    parser.add_argument(
        "--save",
        "-s",
        action="store_true"
    )

    parser.add_argument(
        "--model_name",
        "-m",
        type=str,
        default="res50_cls.pt"
    )

    args = parser.parse_args()
    
    return (
        args.source,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.patience,
        args.save,
        args.model_name
    )

def main():

    (
        src,
        epochs,
        batch_size,
        lr,
        patience,
        save,
        model_name
    ) = parse_args()

    transforms_list = [
        transforms.Resize((224, 224)),
        v2.ToDtype(torch.float32, scale=True)
    ]

    compose = transforms.Compose(transforms_list)

    train = FusionDataset(
        os.path.join(src, "train"),
        compose
    )

    val = FusionDataset(
        os.path.join(src, "val"),
        compose
    )

    trainloader = DataLoader(
        train,
        batch_size=batch_size,
        shuffle=False
    )

    val_loader = DataLoader(
        val,
        batch_size=batch_size,
        shuffle=False
    )
    input ,_  = train.__getitem__(0)
    channels, _, __ = input.shape

    cnn = create_model(len(train.classes), channels)
    train_model(
        cnn,
        trainloader,
        val_loader,
        nn.CrossEntropyLoss(),
        optim.Adam(
            cnn.parameters(),
            lr=lr,
            weight_decay=1e-4
        ),
        epochs,
        patience,
        save,
        model_name
    )

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(str(e))

