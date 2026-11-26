from torchvision.transforms import transforms
from dataloaders import FusionDataset# ImageDataset
from model_utils import create_model, predict_sample
from torchvision.transforms import v2
from torch.utils.data import DataLoader 
import argparse
import torch
import numpy as np
import pandas as pd

def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        "-src",
        type=str,
        default="data/test",
        help="test images source",
    )

    parser.add_argument(
        "--batch_size",
        "-b",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--data",
        "-d",
        default="data.yaml"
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
        default="res50_clf.pt"
    )
    parser.add_argument(
        "--n_classes",
        "-nc",
        type=int,
        default=6
    )

    args = parser.parse_args()
    
    return (
        args.source,
        args.model,
        args.data,
        args.batch_size,
        args.save,
        args.metrics,
        args.n_classes
    )

def main():

    (
        src,
        model_path,
        data,
        batch_size,
        save,
        metrics,
        n_classes,
    ) = parse_args()


    transforms_list = [
        transforms.Resize((224, 224)),
        v2.ToDtype(torch.float32, scale=True)
    ]
    
    compose = transforms.Compose(transforms_list)

    dataset = FusionDataset(
        src,
        compose,
        'test',
        False
    )

    tensor, _ = dataset.__getitem__(0)

    channels, w, h = tensor.shape
    model = create_model(n_classes, channels)

    state_dict = torch.load(
        model_path,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    img_to_idx = {}
    for idx, (img, _) in enumerate(dataset.imgs.imgs):
        img_to_idx[str(img.name)] = idx
        
    df = pd.read_csv("data/raw/fried_eggs.csv")

    imgs = df['img']
    cols = [str(i) for i in range(n_classes)]

    for row_idx, img in enumerate(imgs):
        idx = img_to_idx[img]
        tensor, _ = dataset[idx]
        preds = predict_sample(model, tensor)[0]
        df.loc[row_idx, cols] = preds


    df.to_csv("data/fried_eggs.csv", index=False)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        print(str(e))
