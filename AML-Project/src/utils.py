import hashlib
import random
from copy import copy
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms


SEED = 0
BATCH_SIZE = 64
NUM_WORKERS = 0
IMAGE_SIZE = 64
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
WANDB_PROJECT = 'eurosat-knowledge-distillation'
WANDB_ENTITY = 'aml-uab-2026'
AUGMENTATION = {'rotation_degrees': [0, 90, 180, 270], 'horizontal_flip_p': 0.5}


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def get_project_root():
    root = Path.cwd()
    if root.name == 'notebooks':
        root = root.parent
    assert (root / 'src').is_dir() and (root / 'data').is_dir(), 'Project root not found'
    return root


def random_rotation(x):
    k = torch.randint(0, 4, (1,)).item()
    return torch.rot90(x, k, dims=(-2, -1))


def get_transform(train: bool = False):
    operations = [transforms.ToTensor()]
    if train:
        operations.extend([
            transforms.Lambda(random_rotation),
            transforms.RandomHorizontalFlip(p=AUGMENTATION['horizontal_flip_p'])
        ])
    operations.append(transforms.Normalize(MEAN, STD))
    return transforms.Compose(operations)


def load_data(data_root, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, seed=SEED):
    """Load EuroSAT using the saved stratified split manifest."""
    data_root = Path(data_root)
    split_path = data_root / f'eurosat_split_seed{seed}.npz'
    assert split_path.is_file(), f'Missing split: {split_path}'
    dataset = datasets.EuroSAT(root=data_root, download=False, transform=get_transform())
    dataset.name, dataset.num_classes = 'EuroSAT RGB', len(dataset.classes)
    labels = np.asarray(dataset.targets)
    sample_paths = np.asarray([Path(path).relative_to(data_root).as_posix()
                               for path, _ in dataset.samples])
    with np.load(split_path, allow_pickle=False) as saved:
        assert int(saved['seed']) == seed
        assert np.array_equal(saved['fractions'], [0.70, 0.15, 0.15])
        assert np.array_equal(saved['sample_paths'], sample_paths), 'Dataset file order changed'
        assert np.array_equal(saved['labels'], labels), 'Dataset labels changed'
        assert np.array_equal(saved['classes'], dataset.classes), 'Dataset classes changed'
        idxs = [saved[key] for key in ('train_idxs', 'val_idxs', 'test_idxs')]
    assert len(dataset) == 27000 and dataset.num_classes == 10
    assert tuple(map(len, idxs)) == (18900, 4050, 4050)
    assert np.array_equal(np.sort(np.concatenate(idxs)), np.arange(len(dataset)))

    # separate training and evaluation transforms:
    train_dataset = copy(dataset)
    train_dataset.transform = get_transform(train=True)
    subsets = [torch.utils.data.Subset(train_dataset if i == 0 else dataset, ids.tolist())
               for i, ids in enumerate(idxs)]
    loaders = [torch.utils.data.DataLoader(
        subset, batch_size=batch_size, shuffle=(i == 0), num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=torch.Generator().manual_seed(seed))
        for i, subset in enumerate(subsets)]
    return dataset, *loaders


def split_hash(data_root, seed=SEED):
    path = Path(data_root) / f'eurosat_split_seed{seed}.npz'
    return hashlib.sha256(path.read_bytes()).hexdigest()


STUDENT_CONFIG = {'num_epochs': 20, 'lr': 1e-3, 'l2_reg': 1e-4, 'gamma': 0.95,
                  'early_stopping': True, 'stopping_patience': 5}
TEACHER_CONFIG = {'num_epochs': 20, 'lr': 1e-4, 'l2_reg': 1e-4, 'gamma': 0.95,
                  'early_stopping': True, 'stopping_patience': 5}
