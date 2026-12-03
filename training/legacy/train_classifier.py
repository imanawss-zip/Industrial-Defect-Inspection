"""NEU-DET 6-class grayscale CNN baseline; no external model download."""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

CLASSES = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']

class NEUDataset(Dataset):
    def __init__(self, root, split):
        self.items = [(p, i) for i, label in enumerate(CLASSES)
                      for p in sorted((Path(root) / split / 'images' / label).glob('*.jpg'))]
        if not self.items:
            raise FileNotFoundError(f'No images found for {split} under {root}')
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        path, label = self.items[idx]
        with Image.open(path) as image:
            pixels = np.asarray(image.convert('L'), dtype=np.float32).copy() / 255.0
        return torch.from_numpy(pixels).unsqueeze(0), label

class DefectCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1))
        self.head = nn.Linear(128, len(CLASSES))
    def forward(self, x):
        return self.head(self.features(x).flatten(1))

def evaluate(model, loader, device):
    model.eval()
    confusion = np.zeros((6, 6), dtype=np.int64)
    with torch.no_grad():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(1).cpu().numpy()
            for truth, pred in zip(labels.numpy(), predictions):
                confusion[truth, pred] += 1
    tp = np.diag(confusion)
    precision = tp / np.maximum(confusion.sum(axis=0), 1)
    recall = tp / np.maximum(confusion.sum(axis=1), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return {'accuracy': float(tp.sum() / max(confusion.sum(), 1)),
            'macro_f1': float(f1.mean()), 'per_class_f1': dict(zip(CLASSES, f1.tolist())),
            'confusion_matrix': confusion.tolist()}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='datasets/NEU-DET')
    parser.add_argument('--output', default='models/classifier')
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--smoke-test', action='store_true')
    args = parser.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train = NEUDataset(args.data, 'train')
    validation = NEUDataset(args.data, 'validation')
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(validation, batch_size=args.batch_size, num_workers=0)
    model = DefectCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    output = Path(args.output); output.mkdir(parents=True, exist_ok=True)
    best = -1.0
    history = []
    epochs = 1 if args.smoke_test else args.epochs
    for epoch in range(epochs):
        model.train(); total_loss = 0; seen = 0
        for batch_idx, (images, labels) in enumerate(train_loader):
            if args.smoke_test and batch_idx >= 2:
                break
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward(); optimizer.step()
            total_loss += loss.item() * len(labels); seen += len(labels)
        metrics = evaluate(model, val_loader, device) if not args.smoke_test else {'accuracy': 0.0, 'macro_f1': 0.0}
        history.append({'epoch': epoch + 1, 'train_loss': total_loss / seen, **{k: v for k, v in metrics.items() if isinstance(v, float)}})
        print(f'Epoch {epoch+1}/{epochs}: loss={total_loss/seen:.4f}, val_accuracy={metrics["accuracy"]:.4f}, val_macro_f1={metrics["macro_f1"]:.4f}', flush=True)
        if args.smoke_test or metrics['macro_f1'] > best:
            best = metrics['macro_f1']
            torch.save({'state_dict': model.state_dict(), 'classes': CLASSES, 'epoch': epoch+1}, output / 'best.pt')
            if not args.smoke_test:
                (output / 'validation_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    with (output / 'history.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['epoch', 'train_loss', 'accuracy', 'macro_f1'])
        writer.writeheader(); writer.writerows(history)
    model.load_state_dict(torch.load(output / 'best.pt', map_location=device, weights_only=True)['state_dict'])
    model.eval().cpu()
    torch.onnx.export(model, (torch.randn(1, 1, 200, 200),), str(output / 'classifier.onnx'),
                      input_names=['image'], output_names=['logits'], opset_version=17,
                      dynamo=False)
    (output / 'classes.json').write_text(json.dumps(CLASSES, indent=2), encoding='utf-8')
    print('Saved weights, ONNX export, class labels, and history to', output)
    if args.smoke_test:
        print('SMOKE TEST ONLY: reported validation metrics are placeholders, not measured results.')

if __name__ == '__main__':
    main()
