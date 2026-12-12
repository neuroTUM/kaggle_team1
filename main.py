import hydra
import numpy as np
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig

from data import EEGData
from models.ml.shrinkage_lda import MOVE, REST


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(config: DictConfig):
    # Hydra runs inside outputs/<date>/<time>, so the data path is made absolute first
    fs = config.data.sampling_rate
    eeg_data = EEGData(to_absolute_path(config.data.path), fs)

    # instantiate() builds the class named by _target_ in each config file
    preprocessing_config = config.preprocessing
    preprocessing = instantiate(preprocessing_config.preprocessing)
    artifact_removal = instantiate(preprocessing_config.artifact_removal)  # asr
    ica = instantiate(preprocessing_config.ica, _convert_="all")
    filter_bank = instantiate(preprocessing_config.filtering)
    feature_config = config.feature_extraction
    feature_extraction = {
        name: instantiate(feature_config[name]) for name in feature_config.use
    }
    model = instantiate(config.model)

    features = {name: [] for name in feature_extraction}
    labels, subjects = [], []
    for subject, raw, markers in zip(
        eeg_data.subject_list, eeg_data.raw_data_list, eeg_data.labels_list
    ):
        # (channels, samples), without the time column
        signal = raw.get_data(picks="eeg")
        markers = np.array(markers, dtype=str)

        # 1. Filtering: mean removal, notch and band-pass on the raw signal
        cleaned = preprocessing(signal)

        # 2. ASR: detect and reconstruct noisy components of the filtered broadband signal
        if config.cleaning.asr:
            cleaned = artifact_removal(cleaned)

        # Apply ICA
        if config.cleaning.ica:
            cleaned = ica(raw, cleaned)

        # 3. Other preprocessing: split into frequency bands, then epoch around the cues
        bands = filter_bank(cleaned)
        trials, cues = preprocessing.epoch_data(
            bands, markers, ["move", "rest"], config.window.tmin, config.window.tmax, fs
        )

        # 4. Feature extraction
        for name, extractor in feature_extraction.items():
            features[name].append(extractor.transform(trials))
        labels.append(np.where(cues == "move", MOVE, REST))
        subjects += [subject] * len(cues)

    features = {name: np.concatenate(parts) for name, parts in features.items()}
    labels, subjects = np.concatenate(labels), np.array(subjects)

    predictions = np.zeros_like(labels)
    for subject in np.unique(subjects):
        test = subjects == subject
        train_features = {name: X[~test] for name, X in features.items()}
        test_features = {name: X[test] for name, X in features.items()}
        model.fit(train_features, labels[~test])
        predictions[test] = model.predict(test_features)
        accuracy = (predictions[test] == labels[test]).mean()
        print(f"{subject}: accuracy {accuracy:.3f} on {test.sum()} trials")
    accuracy = (predictions == labels).mean()
    print(f"All participants: accuracy {accuracy:.3f} on {len(labels)} trials")


if __name__ == "__main__":
    main()
