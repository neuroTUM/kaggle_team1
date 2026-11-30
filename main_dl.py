"""Deep-learning pipeline: EEGNet trained per subject.

Only DL-allowed preprocessing is used: mean removal, 50 Hz notch, 1-100 Hz band-pass
and per-trial z-scoring. Runs 1-3 are the training data; the test file is predicted.
"""

from collections import deque
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig
from sklearn.model_selection import StratifiedKFold
from torch import nn
from tqdm import tqdm

from data.eegdata import EEGData

EEG_CHANNELS = ["Fz", "C3", "Cz", "C4", "PO7", "Pz", "PO8", "Oz"]
LABELS = {"rest": 0, "move": 1}


def epoch(signal, markers, cue_names, preprocessing, window, fs, file_name):
    """Filter the continuous signal, drop cues whose window passes the end, then epoch"""
    filtered = preprocessing(signal)
    markers = markers.copy()
    end = round(window.tmax * fs)
    onsets = np.flatnonzero(np.isin(markers, cue_names))
    too_late = onsets[onsets + end > signal.shape[-1]]
    if len(too_late):
        print(f"  warning: {file_name}: dropping {len(too_late)} cue(s) at end of file")
        markers[too_late] = ""
    return preprocessing.epoch_data(
        filtered, markers, cue_names, window.tmin, window.tmax, fs
    )


def zscore(trials: np.ndarray) -> np.ndarray:
    """Normalise each trial and channel to zero mean, unit variance"""
    mean = trials.mean(axis=-1, keepdims=True)
    std = trials.std(axis=-1, keepdims=True) + 1e-8
    return (trials - mean) / std


def to_tensor(trials: np.ndarray, device: torch.device) -> torch.Tensor:
    x = torch.tensor(trials, dtype=torch.float32).unsqueeze(1)  # (n, 1, ch, t)
    return x.to(device)


def get_device(name: str) -> torch.device:
    """'auto' picks the GPU when one is available, otherwise the CPU"""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"device={name!r} requested but CUDA is not available "
            f"(torch {torch.__version__}). Install the CUDA build of torch."
        )
    return torch.device(name)


def train(
    config, X: np.ndarray, y: np.ndarray, seed: int, device: torch.device
) -> nn.Module:
    torch.manual_seed(seed)  # also seeds the GPU
    model = instantiate(config.model, n_channels=X.shape[1], n_samples=X.shape[2])
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.lr)
    loss_fn = nn.CrossEntropyLoss()
    # The whole subject fits in GPU memory (~4 MB), so copy it once up front
    X_t = to_tensor(X, device)
    y_t = torch.tensor(y, dtype=torch.long, device=device)
    generator = torch.Generator().manual_seed(seed)

    model.train()
    running_loss = deque(maxlen=10)
    pbar = tqdm(range(config.training.epochs), desc="Epoch")
    for _ in pbar:
        # Shuffle on the CPU generator so the order is the same on every device
        order = torch.randperm(len(X_t), generator=generator).to(device)
        for i in range(0, len(order), config.training.batch_size):
            batch = order[i : i + config.training.batch_size]
            if len(batch) < 2:  # BatchNorm needs more than one sample
                continue
            optimizer.zero_grad()
            loss = loss_fn(model(X_t[batch]), y_t[batch])

            loss.backward()
            running_loss.append(loss.item())
            optimizer.step()

        pbar.set_postfix(loss=sum(running_loss) / len(running_loss))

    return model


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    return model(to_tensor(X, device)).argmax(dim=1).cpu().numpy()


@hydra.main(version_base=None, config_path="config", config_name="config_dl")
def main(config: DictConfig):
    fs = config.data.sampling_rate
    seed = config.training.seed
    device = get_device(config.training.device)
    if device.type == "cuda":
        print(f"Using GPU: {torch.cuda.get_device_name(device)}")
        # Deterministic cuDNN kernels so runs with the same seed give the same result
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        print("Using CPU")
    preprocessing = instantiate(config.preprocessing.preprocessing)
    out_dir = Path(HydraConfig.get().runtime.output_dir)

    print("Loading training data...")
    eeg_data = EEGData(to_absolute_path(config.data.path), fs, lazy_load=True)
    print("Loading test data...")
    eeg_test_data = EEGData(to_absolute_path(config.data.test_path), fs, lazy_load=True)

    results, predictions = [], []
    for subject in sorted(set(eeg_test_data.subject_list)):
        print(f"\n{subject}: loading")
        X_parts, y_parts = [], []
        for signal, markers in eeg_data[subject]:
            signal = signal.get_data(picks="eeg")
            trials, cues = epoch(
                signal,
                markers,
                list(LABELS),
                preprocessing,
                config.window,
                fs,
                subject,
            )
            X_parts.append(trials)
            y_parts.append([LABELS[c] for c in cues])
        X, y = zscore(np.concatenate(X_parts)), np.concatenate(y_parts)

        signal, markers = eeg_test_data[subject][0]  # Expect only one
        signal = signal.get_data(picks="eeg")
        X_test, _ = epoch(
            signal,
            markers,
            ["cue_start"],
            preprocessing,
            config.window,
            fs,
            subject,
        )
        X_test = zscore(X_test)

        # Cross-validation on the subject's training trials
        folds = StratifiedKFold(
            config.training.n_folds, shuffle=True, random_state=seed
        )
        fold_acc = []
        for k, (tr, va) in enumerate(folds.split(X, y)):
            print(f"Testing fold {k}:")
            model = train(config, X[tr], y[tr], seed + k, device)
            fold_acc.append(float((predict(model, X[va], device) == y[va]).mean()))
        acc = float(np.mean(fold_acc))
        print(
            f"{subject}: {len(y)} train / {len(X_test)} test trials, CV acc {acc:.3f}"
        )
        results.append({"subject": subject, "cv_accuracy": acc})

        # Final model on all training trials, then predict the test trials
        print("Train on all trials:")
        model = train(config, X, y, seed, device)
        names = {v: k for k, v in LABELS.items()}
        predictions += [names[p] for p in predict(model, X_test, device)]

    results = pd.DataFrame(results)
    print(f"Mean CV accuracy: {results.cv_accuracy.mean():.3f}")
    results.to_csv(out_dir / "cv_results.csv", index=False)
    pd.DataFrame({"ID": range(len(predictions)), "TARGET": predictions}).to_csv(
        out_dir / "submission.csv", index=False
    )
    print(f"Wrote {len(predictions)} predictions to {out_dir / 'submission.csv'}")


if __name__ == "__main__":
    main()
