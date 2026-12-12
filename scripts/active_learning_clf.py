import os


from torch.utils.data import DataLoader
import torch.optim as optim
from pathlib import Path

import shutil
import torch
import argparse
import torch.nn as nn
from torchvision.datasets import ImageFolder
from dataloaders import ImageDataset
from img_utility import default_transform, augmentation
from collections import Counter
from model_utils import (
    create_model,
    active_learning_loop,
    predict
)

torch.manual_seed(42)

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dest",
        "-d",
        type=str,
        default="data/eggs_state",
        help="dest to save labeled images",
    )

    parser.add_argument(
        "--source",
        "-s",
        type=str,
        default="data/crops_pred",
        help="source is the train images to label",
    )

    parser.add_argument(
        "--model_name",
        "-m",
        type=str,
        default="resnet__1.pt",
        help="load the pre-trained model for active",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--learning_rate",
        "-lr",
        type=float,
        default=0.001
    )
    parser.add_argument(
        "--patience",
        "-p",
        type=int,
        default=5
    )

    parser.add_argument(
        "--epochs",
        "-e",
        type=int,
        default=10,
        help="number of epochs",
    )

    parser.add_argument(
        "--label",
        "-l",
        action='store_true'
    )
    parser.add_argument(
        "--save_model",
        "-sm",
        action="store_true",
    )

    parser.add_argument(
        "--label_conf",
        "-lc",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--augs",
        "-a",
        default=[],
        action='append'
    )

    parser.add_argument(
        "--rounds",
        "-r",
        default=4,
        # action='append'
    )
    args = parser.parse_args()

    return (
        args.dest,
        args.source,
        args.model_name,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.patience,
        args.save_model,
        args.label_conf,
        args.label,
        args.augs,
        args.rounds
    )

def main():

    (
        dest,
        source,
        model_name,
        epochs,
        batch_size,
        learning_rate,
        patience,
        save_model,
        label_conf,
        label,
        augs,
        rounds,
    ) = parse_args()

    dst = Path(dest)
    src = Path(source)
    to_label_dir = dst / "to_label"
    to_label_dir.mkdir(exist_ok=True)

    # augmentation(dst/ "train", augs)

    imgs = ImageFolder(dst / "train")
    n_classes = len(imgs.classes)
    # class_to_idx = imgs.class_to_idx.copy()

    counts = Counter(imgs.targets)
    class_counts = torch.tensor(
        [counts.get(i, 1) for i in range(n_classes)], dtype=torch.float32
    )

    weights = 1.0 / class_counts
    weights = weights / weights.mean()

    del imgs

    model = create_model(
        n_classes=n_classes,
        channels=None,
        cnn_a='resnet50',
        weights=None
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"
    n_workers = 4 if is_cuda else 0

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)


    src_dataset = ImageDataset(src, default_transform(), False)
    src_dataloader = DataLoader(
        src_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=n_workers,
        pin_memory=is_cuda,
        persistent_workers=(n_workers > 0),
        prefetch_factor=2 if n_workers > 0 else None,
    )

    print(f"device used {device}, number of workers : {n_workers}")
    active_learning_loop(
        model,
        criterion,
        optimizer,
        dst,
        src_dataset,
        src_dataloader,
        to_label_dir,
        augs,
        model_name,
        label_conf,
        epochs,
        patience,
        batch_size,
        rounds,
        save_model,
        n_workers,
        device
    )

    # if label:

    #     labeled_dir = Path(dst / "labeled")
    #     labeled_dir.mkdir(exist_ok=True)

    #     for cls in class_to_idx:
    #         (labeled_dir / cls).mkdir(exist_ok=True)

    #     src_probs, preds = predict(model, src_dataloader)
    #     high_conf_indices = [i for i, prob in enumerate(src_probs) if prob >= label_conf]

    #     for idx in high_conf_indices:

    #         label = preds[idx]
    #         name = class_to_idx[label]
    #         img, _ = src_dataset.imgs[idx]


    #         target_dir = dst / "train"/ name

    #         shutil.copy(img, target_dir)
    #         print(f"{img} copied to {str(target_dir)}")



if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print("exception :", str(e))