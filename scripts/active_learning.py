import shutil
from pathlib import Path
import torch
import argparse
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

from src.model_utils import (
    create_model,
    load_model,
    train_model,
    load_transformed_imgs,
    predict
)

torch.manual_seed(42)

class_names = {
    0: "broken_yolk",
    1: "overcooked_turned",
    2: "undercooked",
    3: "well_cooked"
}

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dest",
        "-dst",
        type=str,
        default="data/eggs_qualities/",
        help="dest to save labeled images",
    )

    parser.add_argument(
        "--source",
        "-src",
        type=str,
        default="data/raw/train",
        help="source is the train images to label",
    )

    parser.add_argument(
        "--model_path",
        "-m",
        type=str,
        default=None,
        help="load the pre-trained model for active",
    )
    parser.add_argument(
        "--batch-size",
        "-b",
        type=int,
        default=8,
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
        "--confidence",
        "-c",
        type=float,
        default=0.6,
        help="confidence threshold for manual labeling",
    )

    parser.add_argument(
        "--epochs",
        "-e",
        type=int,
        default=10,
        help="number of epochs",
    )

    parser.add_argument(
        "--operation",
        "-op",
        default='train',
        choices=['train', 'predict', 'label'],
        help="operation type",
    )
    parser.add_argument(
        "--save_model",
        "-s",
        action="store_true",
    )
    parser.add_argument("--n_classes", "-nc", type=int, default=4)

    args = parser.parse_args()

    return (
        args.dest,
        args.source,
        args.model_path,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.patience,
        args.confidence,
        args.operation,
        args.save_model,
        args.n_classes
    )


def main():

    (
        dst,
        src,
        model_path,
        epochs,
        batch_size,
        lr,
        patience,
        conf,
        operation,
        save_model,
        n_classes
    ) = parse_args()

    model = create_model(n_classes) if model_path is None else load_model(model_path)

    dest_root = Path(dst)

    if operation == 'train':
        train_imgs = load_transformed_imgs(dest_root / "train")
        val_imgs = load_transformed_imgs(dest_root / "val")
        
        train_model(
            model,
            DataLoader(train_imgs, shuffle=True, batch_size=batch_size),
            DataLoader(val_imgs, shuffle=False, batch_size=batch_size),
            nn.CrossEntropyLoss(),
            optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4),
            epochs,
            patience,
            save_model
        )
    else:
        imgs = load_transformed_imgs(src)
        y_probs, y_preds = predict(
            model,
            DataLoader(imgs, batch_size, shuffle=False)
        )

        if operation == 'predict':
            low_conf_indices = [i for i, prob in enumerate(y_probs) if prob < conf]

            for idx in low_conf_indices:
                img, _ = imgs.samples[idx]
                shutil.move(img, dst + "to_label")
        else:

            for i, (img, _) in enumerate(imgs.samples):
                if y_probs[i] <= conf:
                    cn = y_preds[i]
                    try:
                        shutil.move(img, dest_root / operation / class_names[cn])
                    except Exception as e:
                        print(str(e))
                        continue

if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print("exception :", str(e))