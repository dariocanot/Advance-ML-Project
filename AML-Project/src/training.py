import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from matplotlib.ticker import PercentFormatter


class TrainingMetrics:
    def __init__(self):
        self.train_loss = []
        self.train_acc = []
        self.batch_sizes = []
        self.val_loss = []
        self.val_acc = []
        self.step = 0
        self.epoch = 0
        self.epoch_steps = [0]
        self.history = []

    def log_train(self, loss: float, acc: float, batch_size: int):
        self.train_loss.append(loss)
        self.train_acc.append(acc)
        self.batch_sizes.append(batch_size)
        self.step += 1

    def log_val(self, loss: float, acc: float):
        assert self.step > self.epoch_steps[-1]
        self.val_loss.append(loss)
        self.val_acc.append(acc)
        self.epoch_steps.append(self.step)
        self.epoch += 1

    @property
    def epoch_loss(self):
        start, end = self.epoch_steps[-2:]
        return (float(np.average(self.train_loss[start:end], weights=self.batch_sizes[start:end])),
                self.val_loss[-1])

    @property
    def epoch_acc(self):
        start, end = self.epoch_steps[-2:]
        return (float(np.average(self.train_acc[start:end], weights=self.batch_sizes[start:end])),
                self.val_acc[-1])

    @property
    def best_val_acc(self):
        return max(self.val_acc)

    def plot(self, title=None):
        history = pd.DataFrame(self.history)
        fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 4))
        for split in ('train', 'val'):
            loss_ax.plot(history['epoch'], history[f'{split}/loss'], label=split)
            acc_ax.plot(history['epoch'], history[f'{split}/acc'], label=split)
        loss_ax.set(xlabel='Epoch', ylabel='Cross-entropy loss')
        acc_ax.set(xlabel='Epoch', ylabel='Accuracy', ylim=(0, 1))
        acc_ax.yaxis.set_major_formatter(PercentFormatter(1))
        loss_ax.legend()
        acc_ax.legend()
        fig.suptitle(title)
        fig.tight_layout()
        return fig


def get_batch_acc(pred, y):
    return (pred.argmax(dim=1) == y).float().mean().item()


def evaluate_model(model: nn.Module, val_loader, loss_func=None):
    """Return sample-weighted cross-entropy and accuracy."""
    if loss_func is None:
        loss_func = nn.CrossEntropyLoss()
    device = next(model.parameters()).device
    model.eval()
    total_loss, total_correct, num_samples = 0., 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            total_loss += loss_func(pred, y).item() * y.size(0)
            total_correct += (pred.argmax(dim=1) == y).sum().item()
            num_samples += y.size(0)
    return total_loss / num_samples, total_correct / num_samples


def train_model(model: nn.Module, train_loader, val_loader, num_epochs: int,
                lr: float, l2_reg: float, gamma: float, checkpoint_path,
                config: dict, run=None):
    """Train a supervised classifier and save its best validation checkpoint."""
    device = next(model.parameters()).device
    loss_func = nn.CrossEntropyLoss()
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=l2_reg)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
    metrics = TrainingMetrics()
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.
    start = time.perf_counter()

    for e in range(num_epochs):
        epoch_start = time.perf_counter()
        model.train()
        # preserve the running statistics of frozen batch normalization layers:
        for name in getattr(model, 'frozen_blocks', ()):
            getattr(model, name).eval()
        epoch_lr = opt.param_groups[0]['lr']
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            pred = model(x)
            loss = loss_func(pred, y)
            loss.backward()
            opt.step()
            metrics.log_train(loss.item(), get_batch_acc(pred, y), y.size(0))

        val_loss, val_acc = evaluate_model(model, val_loader, loss_func)
        metrics.log_val(val_loss, val_acc)
        train_loss, _ = metrics.epoch_loss
        train_acc, _ = metrics.epoch_acc
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({'model_state_dict': model.state_dict(), 'epoch': e + 1,
                        'val_acc': val_acc, 'val_loss': val_loss,
                        'config': config}, checkpoint_path)

        if device.type == 'cuda':
            torch.cuda.synchronize()
        row = {'epoch': e + 1, 'train/loss': train_loss, 'train/acc': train_acc,
               'val/loss': val_loss, 'val/acc': val_acc,
               'val/best_acc': best_val_acc, 'learning_rate': epoch_lr,
               'epoch_seconds': time.perf_counter() - epoch_start}
        metrics.history.append(row)
        if run is not None:
            run.log(row)
        print(f'epoch:{e+1:>3} | loss: {train_loss:.4f} | {val_loss:.4f}   '
              f'acc: {train_acc:.2%} | {val_acc:.2%}')
        scheduler.step()

    metrics.training_seconds = time.perf_counter() - start
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f'Best validation accuracy: {metrics.best_val_acc:.2%} (epoch {checkpoint["epoch"]})')
    return metrics
