# Zero-Shot Voice Conversion for Indic Languages through Continuous Flow Matching and Discrete Masked Diffusion

This repository provides code for the paper's two proposed models, **EZ-VC-2** and **OmniVC**. Both adapt pretrained text-to-speech models by replacing text conditioning with discrete speech units derived from Xeus representations. Given a **source utterance** and a **reference utterance** from the desired speaker, the models aim to preserve the source content while transferring the reference speaker's voice.

| System | TTS backbone | Voice-conversion approach | Start here |
| --- | --- | --- | --- |
| **EZ-VC-2** | F5-TTS | Continuous flow matching conditioned on discrete Xeus speech units | [EZ-VC-2 README](EZ-VC-2/README.md) |
| **OmniVC** | OmniVoice | Discrete masked diffusion conditioned on Xeus semantic units and acoustic tokens | [OmniVC README](OmniVC/readme.md) |

Listen to examples on the [demo page](https://indicvc.github.io/Demo/), which is hosted separately from the model code.

## Repository layout

```text
./
├── README.md                 # This overview
├── EZ-VC-2/                 # Flow-matching model, training and inference
├── OmniVC/                  # Masked-diffusion model, training and inference
└── eval_datasets/           # Shared evaluation manifests
```

The two models have **different dependencies and commands**. Install and run each from its own directory. The shared `eval_datasets/` folder holds manifests; it does not contain all source and reference audio. Update the paths in each `test_set_wav.scp` to point to your local audio files before running inference or evaluation.

## Getting started

## Evaluation data

The shared manifests are organized as follows:

| Directory | Contents |
| --- | --- |
| [mono_lingual_cross_speaker/](eval_datasets/mono_lingual_cross_speaker/) | Telugu, Tamil, Hindi, Punjabi, and Bengali cross-speaker pairs |
| [mono_lingual_cross_speaker_ivr_only/](eval_datasets/mono_lingual_cross_speaker_ivr_only/) | IndicVoices-R-only pairs for the same five languages |
| [kathbath/](eval_datasets/kathbath/) | Kathbath evaluation pairs for the same five languages |
| [common-voices/](eval_datasets/common-voices/) | French (`fr`), German (`de`), and Dutch (`nl`) pairs |

Each language directory has a `test_set.lst` and `test_set_wav.scp`. The list identifies the reference utterance in column 1 and the source utterance in column 4. The SCP maps utterance IDs to WAV paths. Use the same pairing for generation and scoring: the generated WAV corresponds to the source utterance in column 4, and speaker similarity compares it with the reference utterance in column 1. Check the model's own evaluation guide for the expected generated filename convention.

Download the audio from the original dataset providers and follow their licenses and usage terms. The [EZ-VC-2 README](EZ-VC-2/README.md#public-dataset-sources) lists the sources used in its preparation and evaluation.

 
## Acknowledgements

EZ-VC-2 builds on [F5-TTS](https://github.com/SWivid/F5-TTS) and [EZ-VC](https://arxiv.org/abs/2505.16691). OmniVC builds on [OmniVoice](https://github.com/k2-fsa/OmniVoice). Please also cite the original model and dataset releases used in your experiments.
