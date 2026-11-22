from torchvision.transforms import transforms
from src.dataloader import FusionDataset
from src.model_utils import load_model, predict
from torchvision.transforms import v2
import argparse
import torch
import os


def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        "-src",
        type=str,
        default="data/raw/test",
        help="test images source",
    )

    parser.add_argument(
        "--batch_size",
        "-b",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--save",
        "-s",
        action="store_true"
    )

    parser.add_argument(
        "--metrics",
        "-mc",
        type=list,
        default=["loss"],
        help="metrics (loss, accuracy, precision)"
    )

    parser.add_argument(
        "--model",
        "-m",
        type=str,
        default="res50_cls.pt"
    )

    args = parser.parse_args()
    
    return (
        args.source,
        args.model,
        args.batch_size,
        args.save,
        args.metrics,
    )

def main():

    (
        src,
        model_path,
        batch_size,
        save,
        metrics
    ) = parse_args()

    weights = torch.load(
        model_path,
        weights_only=True
    )



if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(str(e))
