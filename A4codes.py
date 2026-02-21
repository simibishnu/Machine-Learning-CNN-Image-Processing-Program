import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import torch.optim as optim

class OfficeHomeCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.fc1 = nn.Sequential(
            nn.Linear(10*10*256, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.fc2 = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

        self.classifier = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward_features(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.fc2(x)
        return x

    def forward(self, x):
        feat = self.forward_features(x)
        class_logits = self.classifier(feat)
        return class_logits, feat


def make_transforms_train_in():
    return transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ColorJitter(brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.05),
        transforms.RandomHorizontalFlip(p=0.7),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5]),
    ])

def make_transforms_train_out():
     return transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5]),
    ])

def make_transforms_test():
    return transforms.Compose([
        transforms.Resize((160, 160)),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5], [0.5,0.5,0.5]),
    ])


def learn(path_to_in_domain, path_to_out_domain):
    transform_in = make_transforms_train_in()
    transform_out  = make_transforms_train_out()

    in_dataset = datasets.ImageFolder(path_to_in_domain, transform_in)
    in_loader = DataLoader(in_dataset, batch_size=48, shuffle=True)

    out_dataset = datasets.ImageFolder(path_to_out_domain, transform_out)
    out_loader = DataLoader(out_dataset, batch_size=48, shuffle=True)
    out_iter = iter(out_loader)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OfficeHomeCNN(num_classes=10).to(device)

    ce_loss = nn.CrossEntropyLoss(label_smoothing=0.1)

    optimizer = optim.Adam(model.parameters(), lr=3e-4, weight_decay=3e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    EPOCHS = 30
    lam_conf = 0.1

    model.train()
    for epoch in range(EPOCHS):

        for imgs_in, labels_in in in_loader:

            try:
                imgs_out, _ = next(out_iter)
            except StopIteration:
                out_iter = iter(out_loader)
                imgs_out, _ = next(out_iter)

            imgs_in = imgs_in.to(device)
            labels_in = labels_in.to(device)
            imgs_out = imgs_out.to(device)

            optimizer.zero_grad()

            logits_in, _ = model(imgs_in)
            loss_in = ce_loss(logits_in, labels_in)

            logits_out, _ = model(imgs_out)
            probs_out = F.softmax(logits_out, dim=1)
            log_probs_out = F.log_softmax(logits_out, dim=1)
            entropy_out = -(probs_out * log_probs_out).sum(dim=1)

            loss_conf = -entropy_out.mean()

            loss = loss_in + lam_conf * loss_conf
            loss.backward()
            optimizer.step()

        scheduler.step()

    return model

def compute_accuracy(path_to_eval_path, model):
    transform = make_transforms_test()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    dataset = datasets.ImageFolder(path_to_eval_path, transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            class_logits, _ = model(imgs)
            preds = class_logits.argmax(dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    accuracy = correct/total if total > 0 else 0
    return accuracy