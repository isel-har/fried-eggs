from img_utility import augmentation, load_train_val_imgs
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torchvision import models
from torch.amp import autocast
from tqdm import tqdm
import torch.nn as nn
import shutil
import torch


cnn_archs = {
    'resnet18':models.resnet18,
    'resnet50':models.resnet50,
    'vgg16': models.vgg16
}



def cnn_model(channels, cnn_a, weights):

    func = cnn_archs.get(cnn_a, None)

    if func is None:
        return None

    model = func(weights=weights)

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


def create_model(n_classes, channels=None, cnn_a='resnet50', weights=None):

    model = cnn_model(channels, cnn_a, weights)

    if cnn_a == 'vgg16':
        num_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_features, n_classes)
    else:
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, n_classes)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return model



def get_amp_dtype(device):
    """bf16 if supported, otherwise fall back to fp16 (CUDA) / bf16 (CPU)."""
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.bfloat16


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    criterion,
    device,
    scaler=None,
    scheduler=None,
    max_grad_norm=1.0
):

    model.train()
    amp_dtype = get_amp_dtype(device)
    use_amp = device.type in ("cuda", "cpu")

    total_loss = torch.zeros((), device=device)  # accumulate on device, avoids GPU sync
    correct = torch.zeros((), device=device)
    n = 0

    for inputs, labels in tqdm(dataloader, desc="Training", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        if scaler is not None:  # only needed for fp16
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

        if scheduler is not None:  # assumes a per-step scheduler (e.g. OneCycleLR)
            scheduler.step()

        bs = inputs.size(0)
        total_loss += loss.detach() * bs
        correct += (outputs.argmax(dim=1) == labels).sum()
        n += bs

    return total_loss.item() / n, correct.item() / n


@torch.inference_mode()
def validate(model, dataloader, criterion, device):
    model.eval()
    amp_dtype = get_amp_dtype(device)
    use_amp = device.type in ("cuda", "cpu")

    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    n = 0

    for inputs, labels in tqdm(dataloader, desc="Validation", leave=False):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            outputs = model(inputs)
            loss = criterion(outputs, labels)

        bs = inputs.size(0)
        total_loss += loss.detach() * bs
        correct += (outputs.argmax(dim=1) == labels).sum()
        n += bs

    return total_loss.item() / n, correct.item() / n


def train_model(
    model,
    train_loader,
    val_loader,
    criterion,
    optimizer,
    epochs=1,
    patience=5,
    min_delta=0.0,
    scheduler=None,
    save=True,
    model_name="./resnet50.pt",
    device=torch.device("cpu")
):

    model.to(device)

    scaler = None
    if device.type == "cuda" and get_amp_dtype(device) == torch.float16:
        scaler = torch.amp.GradScaler("cuda")

    best_val_loss = float("inf")
    best_weights = None
    patience_counter = 0
    # history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            scaler=scaler, scheduler=scheduler,
        )
        if val_loader and patience > 0:
            val_loss, val_acc = validate(model, val_loader, criterion, device)

            # for k, v in zip(history, (train_loss, train_acc, val_loss, val_acc)):
            #     history[k].append(v)

            print(f"epoch {epoch}/{epochs} | "
                f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
                f"val loss {val_loss:.4f} acc {val_acc:.3f}")

            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                # keep the copy on CPU to save GPU memory
                best_weights = {k: v.detach().cpu().clone()
                                for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  -> new best val loss {val_loss:.4f}")
            else:
                patience_counter += 1
                print(f"  -> no improvement ({patience_counter}/{patience})")
                if patience_counter >= patience:
                    print("early stopping triggered")
                    break
        else:
            print(f"epoch {epoch}/{epochs} | train loss {train_loss:.4f} acc {train_acc:.3f}")


    if best_weights is not None:
        model.load_state_dict(best_weights)
        if save:
            torch.save(best_weights, model_name)
    else:
        torch.save(model.state_dict(), model_name)

    return model




@torch.inference_mode()
def predict(model, dataloader, use_amp=True):

    model.eval()
    device = next(model.parameters()).device

    probs_list, preds_list = [], []

    for samples, *_ in dataloader:  # works with or without labels
        samples = samples.to(device, non_blocking=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_amp and device.type in ("cuda", "cpu"),
        ):
            logits = model(samples)

        probs = F.softmax(logits.float(), dim=1)  # (B, num_classes)
        preds = logits.argmax(dim=1)
        max_probs, preds = probs.max(dim=1)  # both (B,)
        # logits.argmax(dim=1) 
        probs_list.extend(max_probs.cpu().tolist().copy())
        preds_list.extend(preds.cpu().tolist().copy())

    return probs_list, preds_list


def predict_sample(model, sample):

    batched_sample = sample.unsqueeze(0)

    # model.eval()
    # device = next(model.parameters()).device
    probs = None
    with torch.no_grad():

        logits = model(batched_sample)
        probs = F.softmax(logits, dim=1).numpy()

    return probs



def collect_uncertain_samples(model, src_dataset, src_dataloader, to_label_dir, conf, predict_fn=predict):

    probs, _ = predict_fn(model, src_dataloader)
    low_conf_indices = [i for i, prob in enumerate(probs) if prob < conf]

    copied = []
    for idx in low_conf_indices:
        img_path, _ = src_dataset.imgs[idx]
        shutil.copy(img_path, to_label_dir)
        copied.append(img_path)
        print(f"{img_path} copied to {to_label_dir}")
    return copied


def active_learning_loop(
    model,
    criterion,
    optimizer,
    dst,                  # labeled data dir (train/val are loaded from here)
    src_dataset,          # unlabeled pool (must expose .imgs)
    src_dataloader,       # dataloader over src_dataset (shuffle=False!)
    to_label_dir,         # where uncertain samples get copied for manual labeling
    augs,
    model_name,
    conf=0.7,
    epochs=20,
    patience=5,
    batch_size=32,
    max_rounds=None,      # optional safety cap
    interactive=True,     # ask user after each round
    n_workers=1,
    device=torch.device("cpu")
):
    round_num = 0
    is_cuda = device.type == "cuda"
    while True:

        round_num += 1
        print(f"\nRound: {round_num}/{max_rounds}")

        train, val = load_train_val_imgs(dst)

        train_loader  = DataLoader(
            train,
            batch_size=batch_size,
            shuffle=True,
            num_workers=n_workers,
            pin_memory=is_cuda,
            persistent_workers=(n_workers > 0),
            prefetch_factor=2 if n_workers > 0 else None,
        )
        val_loader  = DataLoader(
            val,
            batch_size=batch_size,
            shuffle=False,
            num_workers=n_workers,
            pin_memory=is_cuda,
            persistent_workers=(n_workers > 0),
            prefetch_factor=2 if n_workers > 0 else None,
        )if val is not None else None

        train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            epochs=epochs,
            patience=patience,
            save=True,
            model_name=model_name
        )

        copied = collect_uncertain_samples(
            model, src_dataset, src_dataloader, to_label_dir, conf
        )

        if copied:
            augmentation(to_label_dir, augs)
            print(f"Copied and augmented {len(copied)} uncertain samples successfully!")
        else:
            print("No uncertain samples found, the model is confident on everything.")
            break

        if max_rounds is not None and round_num >= max_rounds:
            print("Reached max_rounds, stopping.")
            break
        if interactive and input(
            "Type 'yes' to finish, or press Enter for another round: "
        ).strip().lower() == "yes":
            break
        if not interactive:
            break

