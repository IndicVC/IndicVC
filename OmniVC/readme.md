<h1>OmniVC: Zero-Shot Voice Conversion for Indic Languages through Discrete Masked Diffusion</h1>

<p align="left">
  <a href=""><img src="https://img.shields.io/badge/arXiv-Paper-B31B1B.svg"></a>
  &nbsp;
  <a href="https://ez-vc-2.github.io/EZ-VC-2-DEMO"><img src="https://img.shields.io/badge/GitHub.io-Demo_Page-blue?logo=GitHub&style=flat-square"></a>
</p>


OmniVC is a state-of-the-art Indic Voice Conversion architecture which adapts pretrained OmniVoice text-to-speech (TTS) model for voice conversion. It is a discrete masked diffusion model using XEUS-derived semantic units and acoustic token sequences for voice conversion.

**Contents**: [Installation](#installation) | [Training & Evaluation](#training--evaluation) | [Inference](#inference) | [Citation](#citation)

## Installation

Using pip
### pip

> We recommend using a fresh virtual environment (e.g., `conda`, `venv`, etc.) to avoid conflicts.

**Step 1**: Install PyTorch

<details>
<summary>NVIDIA GPU</summary>

```bash
# Install pytorch with your CUDA version, e.g.
pip install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --extra-index-url https://download.pytorch.org/whl/cu128
```
> See [PyTorch official site](https://pytorch.org/get-started/locally/) for other versions installation.

</details>

<details>
<summary>Apple Silicon</summary>

```bash
pip install torch==2.8.0 torchaudio==2.8.0
```

</details>

<details>
<summary>Intel Arc GPU (XPU)</summary>

Intel Arc GPUs (Alchemist and Battlemage architectures) are supported via PyTorch's XPU backend.

1. Install the [Intel GPU drivers](https://dgpu-docs.intel.com/driver/installation.html) for your OS.

2. Install PyTorch with XPU support from Intel's wheel index:

```bash
pip install torch torchaudio --index-url https://pytorch-extension.intel.com/release-whl/stable/xpu/us/
```

> See [Intel's PyTorch XPU guide](https://intel.github.io/intel-extension-for-pytorch/xpu/latest/) for version-specific instructions.

3. Verify the backend is working:

```bash
python -c "import torch; print(torch.xpu.is_available(), torch.xpu.device_count())"
```

**Notes**:
- `flash_attn` is not available on XPU; the model automatically falls back to SDPA.
- Training with packed sequences (`flex_attention`) has partial XPU support; single-GPU SDPA training should work.
- Tested on Arc A310 (Alchemist, 4 GB) and Arc Pro B50 (Battlemage, 16 GB).

</details>

**Step 2**: Install OmniVC (choose one)

```bash
# From the latest source on GitHub (no need to clone)
pip install git+https://github.com/OmniVC.git

# For development (clone first, editable install)
git clone https://github.com/OmniVC.git
cd OmniVC
pip install -e .
```

## Training & Evaluation
**Step 1**: Prepare your training data

Create a JSONL file with id, audio path, text, reference audio path, reference text
```jsonl
{"id": "sample_001", "audio": "/data/audio/001.wav", "text": "Hello world", "ref_audio": "/data/ref_audio/001.wav", "ref_text":"This is the reference text"}
{"id": "sample_002", "audio": "/data/audio/002.wav", "text": "ABC", "ref_audio": "/data/ref_audio/002.wav", "ref_text":"XYZ"}
```

**Step 2**: Convert audio to semantic tokens

Use OmniVC training setup to convert audio to XEUS semantic units.

```bash
python utils/speech2units.py
    --test_list test.jsonl
    --output path/to/output/folder
    --num_units 2000
```

**Step 3**: Configure to adapt Omnivoice-Pretrained model for Omnivc training by editing the config file Omnivc/examples/config/train_config_finetune.json 

```bash
"omnivc": true,
"num_units": 2000,
"token_mapping": "/path-to/examples/config/unicode_token_mapping.txt"
```

**Step 4**: Use CLI tool to train Omnivoice model

```bash
bash examples/run_finetune.sh
```

**Step 5**: Evaluation

```bash
bash examples/run_eval.sh
    --wav_path path/to/generated/audio/files \
    --test_list test.jsonl
```

## Inference

We support batch inference using CLI interface

**Step 1**: Create a JSONL file where each line lists a JSON object with id, source audio path, text, reference/target audio path and reference text as mandatory fields.

Example test.jsonl:
```json
{"id": "id0001", "audio": "path/to/audio.wav", "text": "வணக்கம், எப்படி இருக்கிறீர்கள்?", "ref_audio": "/path/to/ref.wav", "ref_text": "Reference transcript", "instruct": "female, indian accent", "language_id": "ta", "duration": 4.0, "speed": 1.0}
```

**Step 2**: Use the CLI tool for batch inference

```bash
omnivoice-infer-batch \
    --model path/to/checkpoint \
    --test_list test.jsonl \
    --res_dir results/ \
    --omnivc true
```

<!-- ---

## Citation

```bibtex
@article{zhu2026omnivoice,
      title={Zero-Shot Voice Conversion for Indic Languages through Continuous Flow Matching and Discrete Masked Diffusion},
      author={Arigala, Adarsh and Desai, A A and Umesh, Srinivasan},
      journal={},
      year={2027}
}
``` -->