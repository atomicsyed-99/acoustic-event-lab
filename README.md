# Acoustic Event Lab
**From raw waveform to a classifier: diagnosing synthetic signal faults with FFT, spectrograms and MFCCs**

A voice or sensor pipeline can receive a steady test signal, a signal with short missing sections, or a changing-frequency sweep. If the only metric is average loudness, different faults can look deceptively similar. This original lab builds a deterministic diagnostic classifier from scratch in Python, comparing simple time-domain measures against time-frequency features on the exact same clips.

![Waveforms and spectrograms for three held-out synthetic classes](results/spectrogram.svg)

## Run locally
Python 3.12, standard library only.
```bash
python -m unittest discover -s tests -v
python acoustic.py benchmark
python acoustic.py sample dropout /tmp/diagnostic.wav --seed 201
python acoustic.py inspect /tmp/diagnostic.wav
```
The generated WAV is a fictional diagnostic waveform, not voice or music. The CLI accepts mono signed 16-bit PCM at 4 kHz, clips between 64 ms and 10 seconds, no implicit resampling. The fitted model is saved as JSON and can be inspected independently. No API keys, model downloads, or real customer data.

## Architecture
```text
waveform -> frame (256) + Hann window -> radix-2 FFT -> power spectrogram
         |                                                 |
         |                                   triangular mel filters
         |                                    log energies + DCT-II
         |                                                 |
         |                                 mean/std MFCC + centroid + log RMS std
         |                                                 |
   RMS + zero crossing                              feature standardization
         |                                                 |
         +---------------- two kNN classifiers ------------+
                 train -> select k on validation -> frozen test + stress
```
A spectral centroid describes where frequency energy is concentrated. A time-varying centroid captures a sweep; variation in frame energy helps detect missing signal. MFCCs describe the coarse spectral envelope instead of the phase of individual samples.

## Reproducible experiment
All classes share the same distribution of target RMS before independent additive noise. Training uses 120 clips (seed 71); k is selected from 1,3,5,7 using 45 independent validation clips (seed 83). Standardization is fitted only on training data. The 90 clean clips (seed 97) and 90 noisier, harder clips (seed 109) are evaluated exactly once with frozen settings. All are synthetic and balanced across classes.

| Model | Chosen k | Clean test accuracy | Stress accuracy |
|---|---:|---:|---:|
| RMS + zero crossing (time-domain baseline) | 5 | 50.0% (45/90) | 32.2% (29/90) |
| Spectral/temporal features (MFCCs, centroid, energy variability) | 1 | 98.9% (89/90) | 81.1% (73/90) |

Always predicting one class yields 33.3%. On the stress split, spectral features caught 22/30 dropout clips and 21/30 sweeps; eight dropouts looked steady. This is a meaningful failure: the method may miss shorter gaps under louder noise. It does not establish phone-call quality or speech recognition accuracy.

[Full metrics and confusion matrices](results/metrics.json) · [fitted model](results/model.json) · [concept notes](docs/concepts.md) · [exercise](docs/exercise.md) · [LinkedIn draft](docs/linkedin.md)

## Course coverage ledger
Original lab inspired by [AI Engineering from Scratch](https://aiengineeringfromscratch.com/catalog).
| Lesson | Coverage |
|---|---|
| [01.20 Fourier Transform](https://aiengineeringfromscratch.com/learn/math-foundations/fourier-transform) | Implemented radix-2 FFT and verified against direct DFT; not every transform application. |
| [06.01 Audio Fundamentals](https://aiengineeringfromscratch.com/learn/speech-and-audio/audio-fundamentals) | Implemented sampled signals, RMS and PCM encoding; resampling/aliasing experiments pending. |
| [06.02 Spectrograms, Mel Scale & Audio Features](https://aiengineeringfromscratch.com/learn/speech-and-audio/spectrograms-mel-features) | Implemented Hann STFT power spectrogram, mel triangles, log energies and simplified MFCCs. |
| [06.03 Audio Classification](https://aiengineeringfromscratch.com/learn/speech-and-audio/audio-classification) | Implemented kNN on handcrafted features; learned AST/BEATs and speech training pending. |

## Limitations
This diagnostic lab cannot identify real-world acoustic events or infer human speech; it lacks an unknown-class rejection rule, robust resampling, codec/channel simulation, and real annotated audio. The classifier always chooses one of three known classes. Do not deploy it as a production quality gate without labeled data, unknown class handling and independently measured thresholds.

AI-assisted educational implementation, original code/notes and synthetic test signals; no claim of independent implementation or mastery.
