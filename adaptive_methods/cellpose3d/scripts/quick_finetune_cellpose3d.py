#!/usr/bin/env python
"""Small, dependency-light fine-tuning loop for Cellpose3D."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from dataloader.h5_dataloader import MeristemH5Dataset
from models.UNet3D import UNet3D_module


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default="/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/prepared_cellatlas_quick",
    )
    parser.add_argument(
        "--train-list",
        default="/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/prepared_cellatlas_quick/cellatlas_quick_train.csv",
    )
    parser.add_argument(
        "--val-list",
        default="/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/prepared_cellatlas_quick/cellatlas_quick_val.csv",
    )
    parser.add_argument("--pretrained", default="/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/epoch=999.ckpt")
    parser.add_argument("--output", default="/home/cimda/Documents/disk1/zelinli_code/Cellpose3D/results/cellatlas_quick_finetuned.pt")
    parser.add_argument("--patch-size", type=int, nargs=3, default=(32, 64, 64))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--samples-per-epoch", type=int, default=10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def load_pretrained(model, checkpoint_path):
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    if any(key.startswith("network.") for key in state_dict):
        state_dict = {
            key.replace("network.", "", 1): value
            for key, value in state_dict.items()
            if key.startswith("network.")
        }
    else:
        state_dict = {key.replace("module.", "", 1): value for key, value in state_dict.items()}
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"Loaded pretrained weights from {checkpoint_path}")
    if missing:
        print(f"Missing keys: {len(missing)}")
    if unexpected:
        print(f"Unexpected keys: {len(unexpected)}")


def make_dataset(list_path, data_root, patch_size, samples_per_epoch):
    return MeristemH5Dataset(
        list_path=list_path,
        data_root=data_root,
        patch_size=tuple(patch_size),
        image_groups=("data/image",),
        mask_groups=("data/distance", "data/flow_x", "data/flow_y", "data/flow_z"),
        dist_handling="bool_inv",
        data_norm="percentile",
        samples_per_epoch=samples_per_epoch,
    )


def compute_loss(predictions, targets):
    background_loss = F.l1_loss(predictions[:, 0], targets[:, 0])
    flow_losses = []
    weight = targets[:, 0].clamp(min=0.01, max=1.0)
    for channel in (1, 2, 3):
        loss = F.mse_loss(predictions[:, channel], targets[:, channel], reduction="none")
        loss = (loss * weight).sum() / weight.sum().clamp(min=1.0)
        flow_losses.append(loss)
    flow_loss = sum(flow_losses) / len(flow_losses)
    return background_loss + flow_loss, background_loss.detach(), flow_loss.detach()


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    losses = []
    for batch in loader:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        predictions = model(images)
        loss, _, _ = compute_loss(predictions, masks)
        losses.append(float(loss.detach().cpu()))
    model.train()
    return float(np.mean(losses)) if losses else None


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device)
    model = UNet3D_module(
        patch_size=tuple(args.patch_size),
        in_channels=1,
        out_channels=4,
        feat_channels=16,
        out_activation="tanh",
        norm_method="instance",
    ).to(device)
    load_pretrained(model, args.pretrained)

    train_dataset = make_dataset(args.train_list, args.data_root, args.patch_size, args.samples_per_epoch)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = None
    if args.val_list and Path(args.val_list).exists():
        val_dataset = make_dataset(args.val_list, args.data_root, args.patch_size, max(1, args.batch_size))
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    model.train()

    iterator = iter(train_loader)
    last_loss = None
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)

        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        optimizer.zero_grad(set_to_none=True)
        predictions = model(images)
        loss, background_loss, flow_loss = compute_loss(predictions, masks)
        loss.backward()
        optimizer.step()

        last_loss = float(loss.detach().cpu())
        print(
            f"step {step:03d}/{args.steps} "
            f"loss={last_loss:.6f} bg={float(background_loss.cpu()):.6f} flow={float(flow_loss.cpu()):.6f}"
        )

    val_loss = validate(model, val_loader, device) if val_loader is not None else None
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {f"network.{key}": value.detach().cpu() for key, value in model.state_dict().items()},
            "patch_size": tuple(args.patch_size),
            "steps": args.steps,
            "train_loss": last_loss,
            "val_loss": val_loss,
        },
        output,
    )
    print(f"Saved fine-tuned checkpoint: {output}")
    if val_loss is not None:
        print(f"Validation loss: {val_loss:.6f}")


if __name__ == "__main__":
    main()
