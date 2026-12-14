import base64
import hashlib
import random
from copy import copy
from pathlib import Path

import numpy as np
import torch
import wandb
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
# distillation shares the student budget; alpha weights the distillation term (Practical 5):
DISTILLATION_CONFIG = {**STUDENT_CONFIG, 'temperature': 10., 'alpha': 0.5}
# matched tuning grids (04c): 8 KD configurations and 8 label-smoothing strengths, each including its default:
KD_GRID = tuple((temperature, alpha) for temperature in (1., 2., 4., 10.) for alpha in (0.5, 0.9))
LS_GRID = (0., 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4)
# MixUp training strength (04d), lambda ~ Beta(MIXUP_ALPHA, MIXUP_ALPHA); fixed, not tuned:
MIXUP_ALPHA = 0.4

# pinned W&B checkpoints of the trained teacher and baseline student:
TEACHER_ARTIFACT = f'{WANDB_ENTITY}/{WANDB_PROJECT}/teacher-resnet18:v0'
TEACHER_DIGEST = '5a0f0d359160f89a1e941c20960dabf9'
BASELINE_ARTIFACT = f'{WANDB_ENTITY}/{WANDB_PROJECT}/baseline-student:v1'
BASELINE_DIGEST = '6b5bec312fdbb3e31339f4d931cd6278'
DISTILLED_ARTIFACT = f'{WANDB_ENTITY}/{WANDB_PROJECT}/distilled-student:v0'
DISTILLED_DIGEST = 'd99d29fcb3da680cacc36beafefa5496'

# seed replicates of both students (04b); seed 0 is the pinned pair above:
REPLICATE_SEEDS = (1, 2, 3, 4)
_REPLICATE_DIGESTS = {
    1: ('ea18a7fe157c675adab5778dbf381d13', 'ab240529e4a72d7b22e03bf3b56d12d4'),
    2: ('2494653fae59bee0ea2a6a786bf06b96', 'f1cf15e34bdb08c470c3f0224008894d'),
    3: ('ea85b72b9a9525a319313446a0d01739', 'fc2e9779928822c40d887fea64b94589'),
    4: ('97e8fe43fbd22dcafc5c5219d790c71c', '284806f85f7b2cdbe9e1b001de8d0b7e'),
}
SEED_REPLICATES = {
    seed: {'baseline student': (f'{WANDB_ENTITY}/{WANDB_PROJECT}/baseline-student-seed{seed}:v0', baseline),
           'distilled student': (f'{WANDB_ENTITY}/{WANDB_PROJECT}/distilled-student-seed{seed}:v0', distilled)}
    for seed, (baseline, distilled) in _REPLICATE_DIGESTS.items()}


# hyperparameter sweep runs (04c), selected on validation MixUp Brier at seed 0, winners retrained at seeds 1-4:
SWEEP_RUNS = {
    'kd-t1-a0.5-seed0': '843be92ccf92256284b34b99b7efd281',
    'kd-t1-a0.9-seed0': '8f52cd80e3feb3ff263e1146b69a6559',
    'kd-t2-a0.5-seed0': '4a26691001ff7664f580f11ed0f61e8b',
    'kd-t2-a0.9-seed0': '46d53b44064fb525a5aa5ade24dbc04b',
    'kd-t4-a0.5-seed0': 'a99f51f12b8844b8e7807f9aff292cac',
    'kd-t4-a0.9-seed0': '1a1b6d4106b610a41c50e80c03c9a3c4',
    'kd-t10-a0.9-seed0': 'e515e66a7ca5ff8f438160f170c0d181',
    'ls-e0.02-seed0': 'ba417fe826194d52721aa8a412b1e1fd',
    'ls-e0.05-seed0': 'de2b5d5035bbedeaaea54e4ebb083d18',
    'ls-e0.1-seed0': 'db596d3e3a9a97fd5a1241bd61cbea87',
    'ls-e0.15-seed0': 'e8678a46b8e8a2f83474dc126f126c6c',
    'ls-e0.2-seed0': '16b9a0d209060206bad535e258dc73f9',
    'ls-e0.3-seed0': '2783e1909e3a7f858f00f8d4a07cdd94',
    'ls-e0.4-seed0': '093d68cbc69c2487d4617ff0642f3483',
    'kd-t1-a0.9-seed1': 'c1779906933e47ae9850d8326a0c975c',
    'kd-t1-a0.9-seed2': '230ab0fed71834859c7ba356a72b1464',
    'kd-t1-a0.9-seed3': '2eb6257ce8b215b90aab9c5fd79b7555',
    'kd-t1-a0.9-seed4': '6d159e00fdf6d560dff9572ecb2a3e7a',
    'ls-e0.3-seed1': '3176a4aa240839394aa1d74c8391dad0',
    'ls-e0.3-seed2': 'e7db75093fe099a528dd58d2c7531ec3',
    'ls-e0.3-seed3': '46283cc3557deb32405224db8ea6c8b7',
    'ls-e0.3-seed4': '7c481a0c8adcd37d3ce4b110d4f34b5e',
}
SELECTED = {'kd': (1., 0.9), 'ls': 0.3}
TUNED_MODELS = {
    'tuned distillation': {seed: (f'{WANDB_ENTITY}/{WANDB_PROJECT}/kd-t1-a0.9-seed{seed}:v0',
                                  SWEEP_RUNS[f'kd-t1-a0.9-seed{seed}']) for seed in (SEED, *REPLICATE_SEEDS)},
    'tuned label smoothing': {seed: (f'{WANDB_ENTITY}/{WANDB_PROJECT}/ls-e0.3-seed{seed}:v0',
                                     SWEEP_RUNS[f'ls-e0.3-seed{seed}']) for seed in (SEED, *REPLICATE_SEEDS)},
}

# MixUp training extension (04d), pinned after training:
MIXUP_TEACHER_ARTIFACT = f'{WANDB_ENTITY}/{WANDB_PROJECT}/teacher-resnet18-mixup:v0'
MIXUP_TEACHER_DIGEST = '278d8da59930e9b39fcceb76fd5af01d'
_MIXUP_DIGESTS = {
    'kd-mixup-teacher': ('8d1aa7ce7441beffccd2fa715496baec', '58053969dc6d07e7e54898005cb32f10',
                         '7e9b8ef6385efe68527bd206161dbf1f', '2bd932aac3af4608bb06d5ad79d4d3b1',
                         'a01428e20be3eff92c5506319e20eeeb'),
    'mixup-student': ('a8963b1b057a96d84636bc593766163d', '2c06e32e8cccd670fa228787d006bd9c',
                      '449d04d0dc4829f8a8e186f2f1802557', '768ac744a91f826e2022e2784eb45f8b',
                      '0ebb71cb1075522251431784c55b95d7'),
}
MIXUP_MODELS = {
    label: {seed: (f'{WANDB_ENTITY}/{WANDB_PROJECT}/{name}-seed{seed}:v0', _MIXUP_DIGESTS[name][seed])
            for seed in (SEED, *REPLICATE_SEEDS)}
    for label, name in (('KD from MixUp teacher', 'kd-mixup-teacher'), ('MixUp student', 'mixup-student'))
}

def fetch_checkpoint(artifact_path: str, expected_digest: str, checkpoints_root, run=None):
    """Download a pinned W&B model checkpoint once and verify its contents."""
    artifact = run.use_artifact(artifact_path) if run is not None else wandb.Api().artifact(artifact_path)
    assert artifact.digest == expected_digest, f'Unexpected artifact digest: {artifact.digest}'
    filename = artifact_path.split('/')[-1].split(':')[0] + '.pth'
    entry = artifact.get_entry(filename)
    path = Path(checkpoints_root) / filename
    # an existing local checkpoint is never overwritten:
    if not path.is_file():
        entry.download(root=str(checkpoints_root))
    md5 = base64.b64encode(hashlib.md5(path.read_bytes()).digest()).decode()
    assert md5 == entry.digest, f'{path.name} does not match {artifact_path}'
    return path
