"""Train PyTorch ResNet-18 attribute classifier on cropped ISR ImageFolder chips and export ONNX."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def build_classifier(arch: str, num_classes: int, *, pretrained: bool = True) -> nn.Module:
    arch = arch.lower().strip()
    if arch == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    if arch == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    raise ValueError(f"Unsupported architecture: {arch}")


def export_classifier_onnx(model: nn.Module, out_path: Path, *, img_size: int = 128) -> None:
    model.eval()
    cpu_model = model.cpu()
    dummy = torch.randn(1, 3, img_size, img_size, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        cpu_model,
        (dummy,),
        str(out_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )


def train_and_export(
    *,
    data_dir: Path,
    out_dir: Path,
    arch: str = "resnet18",
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 1e-3,
    img_size: int = 128,
    pretrained: bool = False,
    seed: int = 42,
) -> dict[str, object]:
    """Train classifier on train/val ImageFolder splits and export FP32 ONNX weights."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    val_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    train_ds = datasets.ImageFolder(data_dir / "train", transform=train_tf, allow_empty=True)
    val_ds = datasets.ImageFolder(data_dir / "val", transform=val_tf, allow_empty=True)
    classes = list(train_ds.classes)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = build_classifier(arch, len(classes), pretrained=pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_state = None
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_ok = 0
        tr_n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            b = x.shape[0]
            tr_loss += float(loss.item()) * b
            tr_ok += int((logits.argmax(dim=1) == y).sum().item())
            tr_n += b

        model.eval()
        val_ok = 0
        val_n = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_ok += int((logits.argmax(dim=1) == y).sum().item())
                val_n += x.shape[0]

        tr_acc = tr_ok / max(1, tr_n)
        val_acc = val_ok / max(1, val_n)
        history.append({"epoch": float(epoch), "train_loss": tr_loss / max(1, tr_n), "train_acc": tr_acc, "val_acc": val_acc})
        print(f"epoch {epoch}/{epochs} train_acc={tr_acc:.3f} val_acc={val_acc:.3f}")
        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    out_dir.mkdir(parents=True, exist_ok=True)
    pt_path = out_dir / f"argus_{arch}.pt"
    onnx_path = out_dir / f"argus_{arch}.onnx"
    classes_path = out_dir / "classes.json"
    metrics_path = out_dir / "classifier_metrics.json"

    torch.save({"state_dict": model.state_dict(), "classes": classes, "arch": arch, "img_size": img_size}, pt_path)
    classes_path.write_text(json.dumps(classes, indent=2), encoding="utf-8")
    export_classifier_onnx(model, onnx_path, img_size=img_size)

    metrics = {
        "arch": arch,
        "num_classes": len(classes),
        "classes": classes,
        "best_val_acc": round(best_acc, 4),
        "epochs": epochs,
        "history": history,
        "onnx_path": str(onnx_path),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/generated/isr_chips"))
    ap.add_argument("--out-dir", type=Path, default=Path("models/artifacts"))
    ap.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "mobilenet_v3_small"])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img-size", type=int, default=128)
    ap.add_argument("--pretrained", action="store_true")
    args = ap.parse_args()

    metrics = train_and_export(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        arch=args.arch,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        img_size=args.img_size,
        pretrained=args.pretrained,
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
