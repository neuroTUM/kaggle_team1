# Machine-learning pipeline: one classifier per feature class

A machine-learning entry for the cross-participant task, without neural networks. `main.py` predicts every
participant with a model trained on the labelled trials of all other participants (leave one participant out).

## Run

```sh
uv run python main.py data.path="<path to>/Training set"
uv run python main.py "channels=[1,2,3]"   # change any setting from the command line
```

The run prints the accuracy per participant and over all trials.

## Files

| File | Purpose |
|---|---|
| `main.py` | The pipeline, step by step |
| `config/config.yaml` | Data path, filter bands, trial window, channels, cleaning switches |
| `config/feature_extraction/feature_extraction.yaml` | The feature classes and the `use` list |
| `config/model/family_fusion.yaml` | The weight of each feature class |
| `feature_extraction/` | One class per kind of feature, all built on `FeatureExtractionClass` |
| `preprocessing/reference.py` | Covariance matrices and the whitening by the fixation period |
| `models/ml/shrinkage_lda.py` | The classifier, and the labels `REST` and `MOVE` |
| `models/ml/family_fusion.py` | One classifier per feature class, scores added |

## What the pipeline does

1. **Filter** the continuous recording: mean removal, 50 Hz notch, 0.1-80 Hz band-pass.
2. **Clean** (optional): ASR and ICA, switched on with `cleaning.asr=true` and `cleaning.ica=true`.
3. **Filter bank and epoch**: seven frequency bands, then one trial per `move`/`rest` cue from 3 s before the
   cue (the fixation period) to 5 s after it. A cue is skipped if this window does not fit into its recording.
4. **Features**: every class in `feature_extraction.use` turns the trials into numbers.

   | Class | Bands | What it measures |
   |---|---|---|
   | `TangentSpaceFeatures` | 1-4, 4-8, 8-13, 13-20, 20-30 Hz | Power in each channel and how channels move together, 0.5 to 5 s |
   | `SlowPotentialFeatures` | 0.1-2 Hz | Slow voltage shift in ten pieces of 0.2 s from 0.5 to 2.5 s |
   | `TimeDomainParameters` | 1-4, 4-8, 8-13, 13-20, 20-30 Hz | Log variance of the signal and of its first derivative, each channel minus the mean of its four neighbours, 0.5 to 4.5 s |

   `TangentSpaceFeatures` and `SlowPotentialFeatures` express each trial relative to its own fixation period,
   which removes differences in amplitude between recordings and participants. No other trial is involved.
5. **Model**: `FamilyFusion` trains one `ShrinkageLDA` per feature class and adds their scores with the
   weights from `config/model/family_fusion.yaml`; a positive sum means move.

`channels` selects the channels of `TangentSpaceFeatures` and `SlowPotentialFeatures` (0 to 7: Fz, C3, Cz, C4,
PO7, Pz, PO8, Oz). `TimeDomainParameters` always uses all channels for its neighbour subtraction.

## References

- Barachant A, Bonnet S, Congedo M, Jutten C (2012). Multiclass brain-computer interface classification by
  Riemannian geometry. IEEE Trans Biomed Eng 59(4):920-928.
- Chen Y, Wiesel A, Eldar YC, Hero AO (2010). Shrinkage algorithms for MMSE covariance estimation. IEEE
  Trans Signal Process 58(10):5016-5029.
- Kittler J, Hatef M, Duin RPW, Matas J (1998). On combining classifiers. IEEE Trans Pattern Anal Mach Intell
  20(3):226-239.
- Ledoit O, Wolf M (2004). A well-conditioned estimator for large-dimensional covariance matrices. J Multivar
  Anal 88(2):365-411.
