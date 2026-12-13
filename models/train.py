#!/usr/bin/env python3
"""DoseUNet eğitimi -> runs/<ad>/{best.pt,history.json}

En iyi ağırlıklar yalnızca doğrulama (val) kaybının doz terimlerine göre seçilir (spektrum
terimi hariç: modelin asıl işi dozdur). Test bölümü eğitimde okunmaz.

--smoke-test: dosyadaki en çok 5 örnekle iki optimizasyon adımı atıp durur. Yalnızca hattın
baştan sona çalıştığını gösterir; bölüm ayrımı yapmaz ve runs/smoke'taki modelin hiçbir değeri yoktur.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import h5py
import torch
from dataset import DoseDataset
from losses import LossWeights, total_loss, voxel_weight, weighted_mean
from torch.utils.data import DataLoader
from unet3d import DoseUNet

PROJECT = Path(__file__).resolve().parent.parent
SMOKE_SAMPLES = 5
SMOKE_STEPS = 2


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def run_epoch(
    model, loader, shield_end, device, optimizer=None, schedule=None
) -> dict[str, float]:
    """optimizer verilmezse yalnızca değerlendirir. Örnek sayısıyla ağırlıklı ortalama döner."""
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = {name: tensor.to(device) for name, tensor in batch.items()}
            output = model(batch["X"], batch["cond"])
            losses = total_loss(output, batch, shield_end, LossWeights())
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
            weight = voxel_weight(batch["rel_error"], batch["mask"])
            log_error = (output["log_dose"] - batch["log_dose"]).abs()
            losses["log10_mae"] = weighted_mean(log_error, weight)
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach()) * len(batch["X"])
    return {name: value / len(loader.dataset) for name, value in totals.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=PROJECT / "data/dataset.h5")
    parser.add_argument("--name", default="unet")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--base", type=int, default=24)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true", help="5 örnek, 2 adım, sonra dur")
    args = parser.parse_args()
    if args.base < 8 or args.base % 8:
        parser.error("--base 8'in katı olmalı (GroupNorm 8 grup kullanır)")

    torch.manual_seed(args.seed)
    device = pick_device()
    if args.smoke_test:
        with h5py.File(args.data) as f:
            splits = [s for s in ("train", "val", "test") if s in f]
        train = val = DoseDataset(args.data, *splits, limit=SMOKE_SAMPLES)
        args.name, args.epochs = "smoke", 1
        args.batch_size = math.ceil(len(train) / SMOKE_STEPS)
    else:
        train, val = DoseDataset(args.data, "train"), DoseDataset(args.data, "val")
    values = train.data["log_dose"][train.data["mask"]]
    model = DoseUNet(base=args.base, dropout=args.dropout, dose_mean=float(values.mean()),
                     dose_std=float(values.std())).to(device)  # fmt: skip
    train_loader = DataLoader(train, args.batch_size, shuffle=True)
    val_loader = DataLoader(val, args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1.0e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=args.epochs * len(train_loader)
    )

    directory = PROJECT / "runs" / args.name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "best.pt").unlink(missing_ok=True)  # eski model yeni koşunun sonucu sanılmasın
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{device}: {len(train)} eğitim, {len(val)} doğrulama, {parameters:,} parametre")

    history, best = [], float("inf")
    for epoch in range(1, args.epochs + 1):
        start = time.perf_counter()
        record = {
            "epoch": epoch,
            "train": run_epoch(
                model, train_loader, train.shield_end, device, optimizer, schedule
            ),
            "val": run_epoch(model, val_loader, val.shield_end, device),
            "seconds": time.perf_counter() - start,
        }
        if not math.isfinite(record["train"]["total"] + record["val"]["total"]):
            raise SystemExit(f"{epoch}. adımda kayıp sonsuz/NaN oldu; --lr değerini düşürün.")
        history.append(record)
        score = record["val"]["total"] - LossWeights().spectrum * record["val"]["spectrum"]
        if score < best:
            best = score
            torch.save({"model": model.state_dict(), "config": model.config, "epoch": epoch,
                        "train_ids": train.ids}, directory / "best.pt")  # fmt: skip
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            (directory / "history.json").write_text(json.dumps(history, indent=1))
            print(
                f"{epoch:4d}  eğitim {record['train']['total']:.4f}  val {record['val']['total']:.4f}"
                f"  log10 hata {record['val']['log10_mae']:.4f}  {record['seconds']:.1f} s",
                flush=True,
            )
    if args.smoke_test:
        print(f"Duman testi tamam: {len(train_loader)} adım, {', '.join(train.ids)}")


if __name__ == "__main__":
    main()
