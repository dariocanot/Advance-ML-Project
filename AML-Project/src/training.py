import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from matplotlib.ticker import PercentFormatter
from IPython.display import display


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

    def plot(self, title=None, max_epochs=None):
        history = pd.DataFrame(self.history)
        fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 4))
        for split in ('train', 'val'):
            loss_ax.plot(history['epoch'], history[f'{split}/loss'], label=split, marker='o', markersize=3)
            acc_ax.plot(history['epoch'], history[f'{split}/acc'], label=split, marker='o', markersize=3)
        loss_ax.set(xlabel='Epoch', ylabel='Cross-entropy loss')
        acc_ax.set(xlabel='Epoch', ylabel='Accuracy', ylim=(0, 1))
        acc_ax.yaxis.set_major_formatter(PercentFormatter(1))
        best_epoch = int(history.loc[history['val/acc'].idxmax(), 'epoch'])
        for ax in (loss_ax, acc_ax):
            ax.axvline(best_epoch, color='gray', linestyle='--', alpha=0.6,
                       label=f'Best epoch ({best_epoch})')
            ax.grid(alpha=0.2)
            if max_epochs is not None:
                ax.set_xlim(0.5, max_epochs + 0.5)
            ax.legend()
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
                config: dict, run=None, early_stopping: bool = True,
                stopping_patience: int = 5, dynamic_plot: bool = True,
                title: str = 'Training'):
    """Train a supervised classifier and save its best validation checkpoint."""
    assert num_epochs > 0 and stopping_patience > 0
    assert len(train_loader) > 0 and len(val_loader) > 0
    device = next(model.parameters()).device
    loss_func = nn.CrossEntropyLoss()
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=l2_reg)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
    metrics = TrainingMetrics()
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.
    epochs_without_improvement = 0
    metrics.stopped_early = False
    status = display('Training initialized', display_id=True) if dynamic_plot else None
    plot_display = None
    start = time.perf_counter()

    for e in range(num_epochs):
        epoch_start = time.perf_counter()
        model.train()
        # preserve the running statistics of frozen batch normalization layers:
        for name in getattr(model, 'frozen_blocks', ()):
            getattr(model, name).eval()
        epoch_lr = opt.param_groups[0]['lr']
        # update the running training accuracy at regular batch intervals:
        num_batches = len(train_loader)
        update_interval = max(1, num_batches // 20)
        running_correct, running_samples = 0., 0
        for b, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            pred = model(x)
            loss = loss_func(pred, y)
            loss.backward()
            opt.step()
            batch_acc = get_batch_acc(pred, y)
            metrics.log_train(loss.item(), batch_acc, y.size(0))
            running_correct += batch_acc * y.size(0)
            running_samples += y.size(0)
            if status is not None and (b % update_interval == 0 or b == num_batches):
                filled = int(20 * b / num_batches)
                bar = '#' * filled + '-' * (20 - filled)
                status.update(f'Epoch {e + 1}/{num_epochs} | [{bar}] '
                              f'{b}/{num_batches} batches | '
                              f'Train accuracy: {running_correct / running_samples:.2%}')

        if status is not None:
            status.update(f'Epoch {e + 1}/{num_epochs} | Validating... | '
                          f'Train accuracy: {running_correct / running_samples:.2%}')
        val_loss, val_acc = evaluate_model(model, val_loader, loss_func)
        metrics.log_val(val_loss, val_acc)
        train_loss, _ = metrics.epoch_loss
        train_acc, _ = metrics.epoch_acc
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save({'model_state_dict': model.state_dict(), 'epoch': e + 1,
                        'val_acc': val_acc, 'val_loss': val_loss,
                        'config': config}, checkpoint_path)
        else:
            epochs_without_improvement += 1

        if device.type == 'cuda':
            torch.cuda.synchronize()
        row = {'epoch': e + 1, 'train/loss': train_loss, 'train/acc': train_acc,
               'val/loss': val_loss, 'val/acc': val_acc,
               'val/best_acc': best_val_acc, 'learning_rate': epoch_lr,
               'epoch_seconds': time.perf_counter() - epoch_start,
               'epochs_without_improvement': epochs_without_improvement}
        metrics.history.append(row)
        if run is not None:
            run.log(row)
        message = (f'Epoch {e + 1}/{num_epochs} | '
                   f'Train accuracy: {train_acc:.2%} | Validation accuracy: {val_acc:.2%} | '
                   f'Loss: {train_loss:.4f} / {val_loss:.4f}')
        if early_stopping:
            message += f' | Patience: {epochs_without_improvement}/{stopping_patience}'
        if dynamic_plot:
            if status is not None:
                status.update(message)
            fig = metrics.plot(title=title, max_epochs=num_epochs)
            if plot_display is None:
                plot_display = display(fig, display_id=True)
            else:
                plot_display.update(fig)
            plt.close(fig)
        else:
            print(message)
        scheduler.step()

        if (early_stopping and epochs_without_improvement >= stopping_patience
                and e + 1 < num_epochs):
            metrics.stopped_early = True
            print(f'Early stopping after {e + 1} epochs')
            break

    metrics.training_seconds = time.perf_counter() - start
    metrics.epochs_completed = metrics.epoch
    metrics.stop_reason = 'early_stopping' if metrics.stopped_early else 'max_epochs'
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f'Best validation accuracy: {metrics.best_val_acc:.2%} (epoch {checkpoint["epoch"]})')
    return metrics


def distillation_loss(student_pred, teacher_pred, temperature: float):
    """Temperature-scaled KL divergence from teacher to student, multiplied by T^2."""
    student_log_soft = F.log_softmax(student_pred / temperature, dim=1)
    teacher_soft = F.softmax(teacher_pred / temperature, dim=1)
    kl = F.kl_div(student_log_soft, teacher_soft, reduction='batchmean')
    return kl * temperature**2


def train_distillation(student: nn.Module, teacher: nn.Module, train_loader, val_loader,
                       num_epochs: int, lr: float, l2_reg: float, gamma: float,
                       temperature: float, alpha: float, checkpoint_path,
                       config: dict, run=None, early_stopping: bool = True,
                       stopping_patience: int = 5, dynamic_plot: bool = True,
                       title: str = 'Distillation'):
    """Train a student with hard labels and a frozen teacher; save its best validation checkpoint."""
    assert num_epochs > 0 and stopping_patience > 0 and temperature >= 1 and 0 <= alpha <= 1
    assert len(train_loader) > 0 and len(val_loader) > 0
    assert not any(param.requires_grad for param in teacher.parameters()), 'Teacher is not frozen'
    device = next(student.parameters()).device
    loss_func = nn.CrossEntropyLoss()
    # only the student is optimized:
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=l2_reg)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
    metrics = TrainingMetrics()
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.
    epochs_without_improvement = 0
    metrics.stopped_early = False
    status = display('Training initialized', display_id=True) if dynamic_plot else None
    plot_display = None
    start = time.perf_counter()

    for e in range(num_epochs):
        epoch_start = time.perf_counter()
        student.train()
        teacher.eval()
        epoch_lr = opt.param_groups[0]['lr']
        num_batches = len(train_loader)
        update_interval = max(1, num_batches // 20)
        running_correct, running_samples = 0., 0
        kd_loss_sum, total_loss_sum = 0., 0.
        for b, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            pred = student(x)
            with torch.no_grad():
                teacher_pred = teacher(x)
            hard_loss = loss_func(pred, y)
            soft_loss = distillation_loss(pred, teacher_pred, temperature)
            loss = (1 - alpha) * hard_loss + alpha * soft_loss
            loss.backward()
            opt.step()
            batch_acc = get_batch_acc(pred, y)
            # train/loss keeps the hard-label cross-entropy, comparable with the baseline:
            metrics.log_train(hard_loss.item(), batch_acc, y.size(0))
            kd_loss_sum += soft_loss.item() * y.size(0)
            total_loss_sum += loss.item() * y.size(0)
            running_correct += batch_acc * y.size(0)
            running_samples += y.size(0)
            if status is not None and (b % update_interval == 0 or b == num_batches):
                filled = int(20 * b / num_batches)
                bar = '#' * filled + '-' * (20 - filled)
                status.update(f'Epoch {e + 1}/{num_epochs} | [{bar}] '
                              f'{b}/{num_batches} batches | '
                              f'Train accuracy: {running_correct / running_samples:.2%}')

        if status is not None:
            status.update(f'Epoch {e + 1}/{num_epochs} | Validating... | '
                          f'Train accuracy: {running_correct / running_samples:.2%}')
        val_loss, val_acc = evaluate_model(student, val_loader, loss_func)
        metrics.log_val(val_loss, val_acc)
        train_loss, _ = metrics.epoch_loss
        train_acc, _ = metrics.epoch_acc
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save({'model_state_dict': student.state_dict(), 'epoch': e + 1,
                        'val_acc': val_acc, 'val_loss': val_loss,
                        'config': config}, checkpoint_path)
        else:
            epochs_without_improvement += 1

        if device.type == 'cuda':
            torch.cuda.synchronize()
        row = {'epoch': e + 1, 'train/loss': train_loss, 'train/acc': train_acc,
               'train/kd_loss': kd_loss_sum / running_samples,
               'train/total_loss': total_loss_sum / running_samples,
               'val/loss': val_loss, 'val/acc': val_acc,
               'val/best_acc': best_val_acc, 'learning_rate': epoch_lr,
               'epoch_seconds': time.perf_counter() - epoch_start,
               'epochs_without_improvement': epochs_without_improvement}
        metrics.history.append(row)
        if run is not None:
            run.log(row)
        message = (f'Epoch {e + 1}/{num_epochs} | '
                   f'Train accuracy: {train_acc:.2%} | Validation accuracy: {val_acc:.2%} | '
                   f'Loss: {train_loss:.4f} / {val_loss:.4f} | KD loss: {row["train/kd_loss"]:.4f}')
        if early_stopping:
            message += f' | Patience: {epochs_without_improvement}/{stopping_patience}'
        if dynamic_plot:
            if status is not None:
                status.update(message)
            fig = metrics.plot(title=title, max_epochs=num_epochs)
            if plot_display is None:
                plot_display = display(fig, display_id=True)
            else:
                plot_display.update(fig)
            plt.close(fig)
        else:
            print(message)
        scheduler.step()

        if (early_stopping and epochs_without_improvement >= stopping_patience
                and e + 1 < num_epochs):
            metrics.stopped_early = True
            print(f'Early stopping after {e + 1} epochs')
            break

    metrics.training_seconds = time.perf_counter() - start
    metrics.epochs_completed = metrics.epoch
    metrics.stop_reason = 'early_stopping' if metrics.stopped_early else 'max_epochs'
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    student.load_state_dict(checkpoint['model_state_dict'])
    student.eval()
    print(f'Best validation accuracy: {metrics.best_val_acc:.2%} (epoch {checkpoint["epoch"]})')
    return metrics


def mixup_batch(x, y, alpha: float, rng: np.random.Generator, generator: torch.Generator):
    """Blend a batch with a random permutation of itself; lambda ~ Beta(alpha, alpha)."""
    lam = float(rng.beta(alpha, alpha)) if alpha > 0 else 1.
    perm = torch.randperm(x.size(0), generator=generator).to(x.device)
    return lam * x + (1 - lam) * x[perm], y, y[perm], lam


def train_mixup(model: nn.Module, train_loader, val_loader, num_epochs: int,
                lr: float, l2_reg: float, gamma: float, mixup_alpha: float, mixup_seed: int,
                checkpoint_path, config: dict, run=None, early_stopping: bool = True,
                stopping_patience: int = 5, dynamic_plot: bool = True,
                title: str = 'MixUp training'):
    """Train a classifier on MixUp blends of each batch; select the best clean validation checkpoint."""
    assert num_epochs > 0 and stopping_patience > 0 and mixup_alpha >= 0
    assert len(train_loader) > 0 and len(val_loader) > 0
    device = next(model.parameters()).device
    loss_func = nn.CrossEntropyLoss()
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=l2_reg)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=gamma)
    # mixing weights and partners use their own generators, leaving the augmentation stream unchanged:
    rng = np.random.default_rng(mixup_seed)
    generator = torch.Generator().manual_seed(mixup_seed)
    metrics = TrainingMetrics()
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.
    epochs_without_improvement = 0
    metrics.stopped_early = False
    status = display('Training initialized', display_id=True) if dynamic_plot else None
    plot_display = None
    start = time.perf_counter()

    for e in range(num_epochs):
        epoch_start = time.perf_counter()
        model.train()
        # preserve the running statistics of frozen batch normalization layers:
        for name in getattr(model, 'frozen_blocks', ()):
            getattr(model, name).eval()
        epoch_lr = opt.param_groups[0]['lr']
        num_batches = len(train_loader)
        update_interval = max(1, num_batches // 20)
        running_correct, running_samples = 0., 0
        lam_sum = 0.
        for b, (x, y) in enumerate(train_loader, start=1):
            x, y = x.to(device), y.to(device)
            x, y_a, y_b, lam = mixup_batch(x, y, mixup_alpha, rng, generator)
            opt.zero_grad()
            pred = model(x)
            loss = lam * loss_func(pred, y_a) + (1 - lam) * loss_func(pred, y_b)
            loss.backward()
            opt.step()
            # accuracy against the blended labels:
            batch_acc = lam * get_batch_acc(pred, y_a) + (1 - lam) * get_batch_acc(pred, y_b)
            metrics.log_train(loss.item(), batch_acc, y.size(0))
            lam_sum += lam * y.size(0)
            running_correct += batch_acc * y.size(0)
            running_samples += y.size(0)
            if status is not None and (b % update_interval == 0 or b == num_batches):
                filled = int(20 * b / num_batches)
                bar = '#' * filled + '-' * (20 - filled)
                status.update(f'Epoch {e + 1}/{num_epochs} | [{bar}] '
                              f'{b}/{num_batches} batches | '
                              f'Train accuracy: {running_correct / running_samples:.2%}')

        if status is not None:
            status.update(f'Epoch {e + 1}/{num_epochs} | Validating... | '
                          f'Train accuracy: {running_correct / running_samples:.2%}')
        val_loss, val_acc = evaluate_model(model, val_loader, loss_func)
        metrics.log_val(val_loss, val_acc)
        train_loss, _ = metrics.epoch_loss
        train_acc, _ = metrics.epoch_acc
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            torch.save({'model_state_dict': model.state_dict(), 'epoch': e + 1,
                        'val_acc': val_acc, 'val_loss': val_loss,
                        'config': config}, checkpoint_path)
        else:
            epochs_without_improvement += 1

        if device.type == 'cuda':
            torch.cuda.synchronize()
        row = {'epoch': e + 1, 'train/loss': train_loss, 'train/acc': train_acc,
               'train/mean_lambda': lam_sum / running_samples,
               'val/loss': val_loss, 'val/acc': val_acc,
               'val/best_acc': best_val_acc, 'learning_rate': epoch_lr,
               'epoch_seconds': time.perf_counter() - epoch_start,
               'epochs_without_improvement': epochs_without_improvement}
        metrics.history.append(row)
        if run is not None:
            run.log(row)
        message = (f'Epoch {e + 1}/{num_epochs} | '
                   f'Train accuracy: {train_acc:.2%} | Validation accuracy: {val_acc:.2%} | '
                   f'Loss: {train_loss:.4f} / {val_loss:.4f}')
        if early_stopping:
            message += f' | Patience: {epochs_without_improvement}/{stopping_patience}'
        if dynamic_plot:
            if status is not None:
                status.update(message)
            fig = metrics.plot(title=title, max_epochs=num_epochs)
            if plot_display is None:
                plot_display = display(fig, display_id=True)
            else:
                plot_display.update(fig)
            plt.close(fig)
        else:
            print(message)
        scheduler.step()

        if (early_stopping and epochs_without_improvement >= stopping_patience
                and e + 1 < num_epochs):
            metrics.stopped_early = True
            print(f'Early stopping after {e + 1} epochs')
            break

    metrics.training_seconds = time.perf_counter() - start
    metrics.epochs_completed = metrics.epoch
    metrics.stop_reason = 'early_stopping' if metrics.stopped_early else 'max_epochs'
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f'Best validation accuracy: {metrics.best_val_acc:.2%} (epoch {checkpoint["epoch"]})')
    return metrics
