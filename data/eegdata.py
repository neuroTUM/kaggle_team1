import os
from collections import defaultdict
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from tqdm import tqdm


class EEGData:
    def __init__(self, folder_path: str, sampling_rate: float, lazy_load: bool = False):
        """
        Load all files of a folder as a list of MNE raw array and labels

        Parameters:
            lazy_load (bool):
                If True, only load from file when accessed using __get_item__. The only list that is
                filled out is subject_list if set to True.
        """
        self.folder_path = Path(folder_path)
        self.sampling_rate = sampling_rate
        self.lazy_load = lazy_load
        self.subject_list, self.raw_data_list, self.labels_list = self._load_files(
            self.folder_path
        )

        self.data_dict = defaultdict(list)
        self._load_as_dict()

    def _load_files(self, folder: Path) -> tuple[list, list, list]:
        subject_list = []
        raw_data_list = []
        labels_list = []
        for file in tqdm(sorted(os.listdir(folder)), desc="Loading files"):
            if not self.lazy_load:
                raw, labels = self._load_file(folder, file)

                raw_data_list.append(raw)
                labels_list.append(labels)

            subject = file[:4]
            subject_list.append(subject)

        return subject_list, raw_data_list, labels_list

    def _load_file(self, folder: Path, file: str) -> tuple[mne.io.RawArray, np.ndarray]:
        df = pd.read_csv(folder / file, dtype={"Marker_val": str})
        data = df.transpose().to_numpy()

        ch_names = list(df.columns[:-1])  # remove last channel
        ch_types = ["misc"] + ["eeg"] * (data.shape[0] - 2)
        info = mne.create_info(
            ch_names=ch_names, ch_types=ch_types, sfreq=self.sampling_rate
        )

        raw = mne.io.RawArray(data[:-1], info)
        labels = data[-1]

        return raw, labels

    def _load_as_dict(self):
        if self.lazy_load:
            return

        for i in range(len(self.subject_list)):
            subject = self.subject_list[i]

            self.data_dict[subject].append((self.raw_data_list[i], self.labels_list[i]))

    def __getitem__(self, subject):
        if not self.lazy_load:
            return self.data_dict[subject]

        raw_labels_list = []
        subject_files = sorted(
            [f for f in os.listdir(self.folder_path) if subject in f]
        )
        for file in subject_files:
            raw, labels = self._load_file(self.folder_path, file)
            raw_labels_list.append((raw, labels))

        return raw_labels_list
