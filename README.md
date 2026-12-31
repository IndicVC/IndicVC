# Zero-Shot Voice Conversion for Indic Languages through Continuous Flow Matching and Discrete Masked Diffusion

This repository provides code for the paper's two proposed models, **EZ-VC-2** and **OmniVC**. Both adapt pretrained text-to-speech models by replacing text conditioning with discrete speech units derived from Xeus representations. Given a **source utterance** and a **reference utterance** from the desired speaker, the models aim to preserve the source content while transferring the reference speaker's voice.

| System | TTS backbone | Voice-conversion approach | Start here |
| --- | --- | --- | --- |
| **EZ-VC-2** | F5-TTS | Continuous flow matching conditioned on discrete Xeus speech units | [EZ-VC-2 README](EZ-VC-2/README.md) |
| **OmniVC** | OmniVoice | Discrete masked diffusion conditioned on Xeus semantic units and acoustic tokens | [OmniVC README](OmniVC/readme.md) |

Listen to examples on our demo page, which is hosted separately from the model code.

[![Demo Page](https://img.shields.io/badge/GitHub.io-Demo_Page-blue?logo=github&style=flat-square)](https://indicvc.github.io/Demo/)

## Repository layout

```text
./
├── README.md                 # This overview
├── EZ-VC-2/                 # Flow-matching model, training and inference
├── OmniVC/                  # Masked-diffusion model, training and inference
└── eval_datasets/           # Shared evaluation manifests
```

The two models have **different dependencies and commands**. Install and run each from its own directory. The shared `eval_datasets/` folder holds manifests; it does not contain all source and reference audio. Update the paths in each `test_set_wav.scp` to point to your local audio files before running inference or evaluation.

 
## Acknowledgements

EZ-VC-2 builds upon [F5-TTS](https://github.com/SWivid/F5-TTS) and [EZ-VC](https://arxiv.org/abs/2505.16691), while OmniVC builds upon [OmniVoice](https://github.com/k2-fsa/OmniVoice). We sincerely thank the authors and contributors of these projects for open-sourcing their code and making their research accessible to the community.