import os
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


# CONFIG

class CFG:
    image_size = (256, 110)   # pastreaza bine raportul original 128x55
    epochs = 55
    batch_size = 64
    lr = 6e-4
    weight_decay = 1.5e-4
    label_smoothing = 0.03
    patience = 10
    seed = 42
    num_workers = 2
    num_classes = 5
    num_folds = 5
    use_amp = True
    use_tta = True
    num_tta = 4


# SETUP

def seed_everything(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed) # seteaza o variabila de mediu care ajuta la reproductibilitate
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True

seed_everything(CFG.seed)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_dir = "/kaggle/input/datasets/robertobaciu/signal-object-detection/signal-object-detection"

print("Device:", device)
print("Data dir:", data_dir)


# TRANSFORMS

# augmentari pentru train, ca modelul sa vada variante usor diferite ale imaginilor
train_transform = transforms.Compose([
    transforms.Resize(CFG.image_size),

    transforms.RandomApply([
        transforms.RandomAffine(
            degrees=0,
            translate=(0.045, 0.035),
            fill=0,
        )
    ], p=0.70),

    transforms.RandomApply([
        transforms.ColorJitter(
            brightness=0.10,
            contrast=0.16,
            saturation=0.06,
        )
    ], p=0.65),

    transforms.RandomAutocontrast(p=0.15),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# pentru validare pastram doar transformarile necesare, fara augmentari
val_transform = transforms.Compose([
    transforms.Resize(CFG.image_size),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# TTA: mici perturbari la inferenta, apoi facem media predictiilor
tta_transform = transforms.Compose([
    transforms.Resize(CFG.image_size),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.025, 0.020),
        fill=0,
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])



# DATASET
class SignalDataset(Dataset):
    def __init__(self, dataframe, img_dir, transform=None, is_test=False):
        self.df = dataframe.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(self.img_dir / row["id"]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        if self.is_test:
            return image, row["id"]

        label = int(row["label"]) - 1
        return image, torch.tensor(label, dtype=torch.long)


# MODEL - CNN CUSTOM

class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1):
        super().__init__()

        if isinstance(kernel_size, tuple):
            padding = (kernel_size[0] // 2, kernel_size[1] // 2)
        else:
            padding = kernel_size // 2

        self.block = nn.Sequential(
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()

        # strangem informatia spatiala intr-un gate care pune accent pe canale utile
        hidden = max(channels // reduction, 8)

        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)


class ResidualSEBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, drop=0.0):
        super().__init__()

        # bloc rezidual: invata repede si stabil, fara sa piarda usor informatia
        self.conv1 = ConvBNAct(
            in_ch,
            out_ch,
            kernel_size=(7, 3),
            stride=stride,
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(
                out_ch,
                out_ch,
                kernel_size=(3, 5),
                padding=(1, 2),
                bias=False,
            ),
            nn.BatchNorm2d(out_ch),
            SEBlock(out_ch),
        )

        if in_ch != out_ch or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_ch,
                    out_ch,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        out = self.act(out + self.shortcut(x))
        return self.drop(out)


class BetterSignalCNN(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()

        # stem-ul extrage repede trasaturi de baza din imagine
        self.stem = nn.Sequential(
            ConvBNAct(3, 32, kernel_size=(9, 3)),
            ConvBNAct(32, 32, kernel_size=3),
        )

        # blocuri mai adanci pentru trasaturi tot mai abstracte
        self.features = nn.Sequential(
            ResidualSEBlock(32, 48, stride=2, drop=0.02),
            ResidualSEBlock(48, 48, stride=1, drop=0.02),

            ResidualSEBlock(48, 80, stride=2, drop=0.03),
            ResidualSEBlock(80, 80, stride=1, drop=0.03),

            ResidualSEBlock(80, 128, stride=2, drop=0.04),
            ResidualSEBlock(128, 128, stride=1, drop=0.04),
            ResidualSEBlock(128, 128, stride=1, drop=0.04),

            ResidualSEBlock(128, 192, stride=2, drop=0.05),
            ResidualSEBlock(192, 192, stride=1, drop=0.05),

            ResidualSEBlock(192, 256, stride=2, drop=0.06),
            ResidualSEBlock(256, 256, stride=1, drop=0.06),
        )

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # combinam informatia globala din medie si maxim in classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.35),

            nn.Linear(256, 96),
            nn.SiLU(inplace=True),
            nn.Dropout(0.15),

            nn.Linear(96, num_classes),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.features(x)
        x = torch.cat([self.avg_pool(x), self.max_pool(x)], dim=1)
        return self.classifier(x)


# EMA

class EMA:
    def __init__(self, model, decay=0.995):
        # EMA pastreaza o versiune a greutatilor pentru predictii mai stabile
        self.decay = decay
        self.shadow = {}

        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k] = v.detach().clone()

    @torch.no_grad()
    def update(self, model):
        state = model.state_dict()

        for k, v in self.shadow.items():
            v.mul_(self.decay).add_(state[k].detach(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def apply_to(self, model):
        state = model.state_dict()

        for k, v in self.shadow.items():
            state[k].copy_(v)



# TRAIN / VALIDATE HELPERS
def make_loader(dataset, shuffle):
    # DataLoader-ul grupeaza batch-urile si accelereaza citirea datelor
    return DataLoader(
        dataset,
        batch_size=CFG.batch_size,
        shuffle=shuffle,
        num_workers=CFG.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=CFG.num_workers > 0,
    )


@torch.no_grad()
def validate_model(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, 100.0 * correct / total


def train_fold(fold, train_df, val_df):
    print(f"\nFold {fold}/{CFG.num_folds}")

    # datele sunt separate pe fold-uri ca sa facem cross-validation
    train_dataset = SignalDataset(
        train_df,
        data_dir / "train",
        train_transform,
    )

    val_dataset = SignalDataset(
        val_df,
        data_dir / "train",
        val_transform,
    )

    train_loader = make_loader(train_dataset, shuffle=True)
    val_loader = make_loader(val_dataset, shuffle=False)

    model = BetterSignalCNN(CFG.num_classes).to(device)
    ema = EMA(model, decay=0.995)

    criterion = nn.CrossEntropyLoss(label_smoothing=CFG.label_smoothing)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CFG.lr,
        weight_decay=CFG.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=CFG.lr,
        epochs=CFG.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.10,
        div_factor=10,
        final_div_factor=100,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=CFG.use_amp and device.type == "cuda",
    )

    best_acc = 0.0
    counter = 0
    best_path = Path(f"/kaggle/working/best_signal_cnn_fold{fold}.pth")

    for epoch in range(CFG.epochs):
        model.train()

        # bucla principala de train: forward, loss, backward si update
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                "cuda",
                enabled=CFG.use_amp and device.type == "cuda",
            ):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)

            train_loss += loss.item() * labels.size(0)
            train_correct += (outputs.argmax(dim=1) == labels).sum().item()
            train_total += labels.size(0)

        model_eval = copy.deepcopy(model)
        ema.apply_to(model_eval)
        model_eval.eval()

        val_loss, val_acc = validate_model(
            model_eval,
            val_loader,
            criterion,
        )

        train_acc = 100.0 * train_correct / train_total
        avg_train_loss = train_loss / train_total

        print(
            f"Fold {fold} | Epoch {epoch + 1:02d}/{CFG.epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}% | "
            f"LR: {optimizer.param_groups[0]['lr']:.6f}"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            counter = 0
            torch.save(model_eval.state_dict(), best_path)
            print(f"-> Fold {fold} best salvat: {best_acc:.2f}%")
        else:
            counter += 1

        del model_eval

        if counter >= CFG.patience:
            print("Early stopping")
            break

    print(f"Fold {fold} best accuracy: {best_acc:.2f}%")

    del model
    torch.cuda.empty_cache()

    return best_path, best_acc


# K-FOLD TRAINING

# incarcam csv-ul de train si verificam distributia claselor
df = pd.read_csv(data_dir / "train.csv")

print("Train size:", len(df))
print("Class counts:")
print(df["label"].value_counts().sort_index())

skf = StratifiedKFold(
    n_splits=CFG.num_folds,
    shuffle=True,
    random_state=CFG.seed,
)

best_paths = []
fold_scores = []

for fold, (train_idx, val_idx) in enumerate(skf.split(df, df["label"]), 1):
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    best_path, best_acc = train_fold(fold, train_df, val_df)

    best_paths.append(best_path)
    fold_scores.append(best_acc)

print("\nFold scores:", fold_scores)
print("Mean CV:", np.mean(fold_scores))


# SUBMISSION CU ENSEMBLE + TTA

@torch.no_grad()
def predict_logits(model, loader):
    # intoarcem logit-urile brute, nu clasele, ca sa putem face media intre modele
    model.eval()

    all_logits = []
    all_ids = []

    for images, ids in loader:
        images = images.to(device, non_blocking=True)
        outputs = model(images).detach().cpu()

        all_logits.append(outputs)
        all_ids.extend(ids)

    return torch.cat(all_logits, dim=0), all_ids


test_df = pd.read_csv(data_dir / "test.csv")

# dataset-ul de test foloseste doar transformarile simple, fara label-uri
test_dataset = SignalDataset(
    test_df,
    data_dir / "test",
    val_transform,
    is_test=True,
)

test_loader = make_loader(test_dataset, shuffle=False)

final_logits = None
test_ids = None

for model_idx, path in enumerate(best_paths, 1):
    print(f"\nModel {model_idx} prediction: {path}")

    # fiecare fold antrenat contribuie la ensemble-ul final
    model = BetterSignalCNN(CFG.num_classes).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()

    logits, ids = predict_logits(model, test_loader)

    if CFG.use_tta:
        # TTA: rulam de mai multe ori aceeasi imagine cu mici schimbari
        for tta_idx in range(CFG.num_tta):
            tta_dataset = SignalDataset(
                test_df,
                data_dir / "test",
                tta_transform,
                is_test=True,
            )

            tta_loader = make_loader(tta_dataset, shuffle=False)

            tta_logits, _ = predict_logits(model, tta_loader)
            logits += tta_logits

        logits /= (CFG.num_tta + 1)

    if final_logits is None:
        final_logits = logits
        test_ids = ids
    else:
        final_logits += logits

    del model
    torch.cuda.empty_cache()

final_logits /= len(best_paths)

preds = final_logits.argmax(dim=1).numpy() + 1

submission = pd.DataFrame({
    "id": test_ids,
    "label": preds,
})

submission_path = "/kaggle/working/submission_cnn_kfold_ema_tta.csv"
submission.to_csv(submission_path, index=False)

print("\nSubmission saved:", submission_path)
print(submission.head())
