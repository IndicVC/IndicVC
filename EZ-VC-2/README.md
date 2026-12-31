# Zero-Shot Voice Conversion for Indic Languages through Continuous Flow Matching and Discrete Masked Diffusion


## EZ-VC-2

<a href="https://indicvc.github.io/Demo/">
  <img src="https://img.shields.io/badge/GitHub.io-Demo_Page-blue?logo=GitHub&style=flat-square" alt="Demo Page">
</a>


## Installation

Create a Python environment, initialize the submodules, and install this checkout:

```bash
conda create -n ez-vc-2 python=3.10
conda activate ez-vc-2
git submodule update --init --recursive
pip install -e .
pip install 'espnet @ git+https://github.com/wanchichen/espnet.git@ssl'
```

Install a PyTorch build compatible with your GPU before running the GPU commands.

## Download model files and test sets

The download links below are placeholders until the files are uploaded:

| Files | Download link | Place them in |
| --- | --- | --- |
| Trained 500-unit and 2,000-unit checkpoints| **[https://drive.google.com/drive/folders/1TGkP1YR3VLlWxT5-w-xbnlH4lWjDtKNI?usp=sharing]** | `ckpts/` and `kmeans/` |
| Evaluation test sets | **[https://drive.google.com/drive/folders/1Kih8C5BtDURpiXzmlYiGdCFWK0Xuav2_?usp=sharing]** | `../eval_datasets/` (shared under `IndicVC/`) |

Download both the 500-unit and 2,000-unit model files and place them as follows. The 500-unit checkpoint and vocabulary will be added with the download; they are not included in this checkout.

```text
ckpts/
├── F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_500_units/
│   ├── F5TTS_v1_Base_units_500.yaml
│   ├── model_150000.pt
│   └── vocab.txt
└── F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/
    ├── F5TTS_v1_Base_units_2k.yaml
    ├── model_150000.pt
    └── vocab.txt
kmeans/
├── kmeans_500.pkl
├── kmeans_2000.pkl
└── unicode_token_mapping.txt
```

The F5-TTS base checkpoint and vocabulary are available from [SWivid/F5-TTS](https://huggingface.co/SWivid/F5-TTS/tree/main/F5TTS_v1_Base). The Xeus checkpoint is available from [espnet/xeus](https://huggingface.co/espnet/xeus/tree/main/model).

Evaluation manifests live outside this model repository so EZ-VC-2 and OmniVC can use the same test pairs:

```text
IndicVC/
├── EZ-VC-2/
└── eval_datasets/
    ├── mono_lingual_cross_speaker/          # Telugu, Tamil, Hindi, Punjabi, Bengali
    ├── mono_lingual_cross_speaker_ivr_only/ # the same languages, IVR utterances only
    ├── kathbath/                             # the same languages
    └── common-voices/                        # French (fr), German (de), Dutch (nl)
```

The `test_set_wav.scp` files in `../eval_datasets/` contain audio paths such as `/rasa/...`, `/kathbath/...`, and `/common-voices/...`. Replace those placeholder roots with the absolute locations of your downloaded WAVs before inference. Each row must point to an existing audio file.

## Training data preparation

### Public dataset sources

Download the audio from the original dataset providers:

| Dataset | Source | Split noted for this project |
| --- | --- | --- |
| Rasa | [AI4Bharat Rasa](https://huggingface.co/datasets/ai4bharat/Rasa) | Test split for evaluation |
| IndicVoices-R | [AI4Bharat IndicVoices-R](https://huggingface.co/datasets/ai4bharat/indicvoices_r) | Test split for evaluation |
| IndicTTS V2 | [IIT Madras IndicTTS](https://www.iitm.ac.in/donlab/indictts/) | Train split |
| SYSPIN (IISc) | [SPIRE SYSPIN corpus](https://spiredatasets.ee.iisc.ac.in/syspincorpus) | Select the required training split |
| SPICOR TTS (IISc) | [SPIRE dataset catalog](https://spiredatasets.ee.iisc.ac.in/) | Select the required corpus and training split |
| LibriTTS | [OpenSLR LibriTTS](https://www.openslr.org/60/) | Select the required training split |

Follow each dataset's license and usage terms. Keep utterances used for evaluation out of the training split.

Prepare an ESPnet-style directory with at least `wav.scp`; keep `text`, `utt2spk`, `spk2utt`, and `utt2dur` alongside it for the full training manifest. For example:

```text
wav.scp:  utt0001 /absolute/path/to/utt0001.wav
text:     utt0001 transcript or unit text
utt2spk:  utt0001 speaker01
spk2utt:  speaker01 utt0001
utt2dur:  utt0001 4.25
```

For K-means training, we suggest sampling about **50 hours per language**. Use [scripts/units_preparation.sh](scripts/units_preparation.sh) to extract Xeus features, train K-means, extract units, and map unit IDs to Unicode tokens. Edit its input, model, output, GPU, and K-means paths for your setup before running it. The Xeus model directory must contain both `config.yaml` and `xeus_checkpoint_old.pth`.

After editing the script, run it from `scripts/` because its Python commands use relative filenames:

```bash
cd scripts
bash units_preparation.sh
cd ..
```

The unit extractor writes numeric IDs to `units_uc`, plus `units_c` and `units_d`. [scripts/units_to_token_mapping.py](scripts/units_to_token_mapping.py) reads `units_uc` and writes a `text` file containing `utt_id unicode_unit_sequence`. Before running `units_preparation.sh`, set its `input_file` to the extracted `units_uc`, `distinct_tokens_file` to the matching `kmeans/unicode_token_mapping.txt`, and `output_file` to the desired `text` path. The metadata script copies this text as supplied.

### Create `metadata.csv`

Edit the three paths at the top of [scripts/prepare_meta_csv.py](scripts/prepare_meta_csv.py): the training `wav.scp`, the `text` file produced by `units_to_token_mapping.py`, and the output CSV. Run:

```bash
python scripts/prepare_meta_csv.py
```

The resulting CSV has the header `audio_file|text`. `audio_file` must be an **absolute** path to an existing WAV file; `text` is the extracted Unicode unit sequence, not a transcript:

```text
audio_file|text
/absolute/path/to/utt0001.wav|󰀊󰀋󰀌
```

### Prepare Arrow data and vocabulary

Use the dataset directory expected by `F5TTS_v1_Base_units_2k.yaml`:

```bash
python src/f5_tts/train/datasets/prepare_csv_wavs.py \
  /absolute/path/to/metadata.csv \
  data/Multilingual_TTS_Xeus_2000_units_custom \
  --pretrain --workers 16
```

This creates:

```text
data/Multilingual_TTS_Xeus_2000_units_custom/
├── duration.json
├── raw.arrow
└── vocab.txt
```

`--pretrain` builds `vocab.txt` from the unit text. Files with missing audio paths are skipped by the converter.

### Extend F5-TTS embeddings

In [scripts/intilisie_emb.py](scripts/intilisie_emb.py), set `new_vocab_path` to the vocabulary created above. Set `updated_vocab_save_path` to `data/Multilingual_TTS_Xeus_2000_units_custom` and `updated_ckpt_path` to the checkpoint directory configured in `src/f5_tts/configs/F5TTS_v1_Base_units_2k.yaml`. Then run:

```bash
python scripts/intilisie_emb.py
```

The script appends tokens missing from the F5-TTS base vocabulary and initializes their embeddings from existing token embeddings. Keep the resulting checkpoint and vocabulary together. Confirm that the training config's `model.tokenizer_path`, `datasets.name`, and `ckpts.save_dir` point to these prepared files before launching training.

## Training

From the repository root, run:

```bash
accelerate launch --main_process_port 0 src/f5_tts/train/train.py \
  --config-name F5TTS_v1_Base_units_2k.yaml
```

##  inference

Use the first WAV as the **reference voice** and the second WAV as the **source content**. The following example writes `converted.wav` in the current directory:

```bash
xeus_ckpt="$(hf download espnet/xeus model/xeus_checkpoint_old.pth --quiet)"

CUDA_VISIBLE_DEVICES=0 python src/f5_tts/infer/inference_single_pair.py \
  src/f5_tts/infer/examples/english/male_1.wav \
  src/f5_tts/infer/examples/english/female_2.wav \
  converted.wav \
  --config_file ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/F5TTS_v1_Base_units_2k.yaml \
  --ckpt_file ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/model_150000.pt \
  --vocab_file ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/vocab.txt \
  --km_path kmeans/kmeans_2000.pkl \
  --xeus_config_file src/f5_tts/infer/xeus/config.yaml \
  --xeus_ckpt_file "$xeus_ckpt" \
  --token_map_file kmeans/unicode_token_mapping.txt
```

The reference WAVs and their transcripts are listed in [src/f5_tts/infer/examples/references.json](src/f5_tts/infer/examples/references.json).

## Dataset inference

Use [src/f5_tts/infer/inference_dataset.sh](src/f5_tts/infer/inference_dataset.sh) for the provided test-set commands. It resolves model files inside `EZ-VC-2/` and test manifests in the sibling `IndicVC/eval_datasets/` folder. Comment out the sections you do not need and set the output paths before running it. The cross-lingual, LibriSpeech, and Seed-TTS sections require additional manifests that are not yet in `eval_datasets/`.

```bash
bash src/f5_tts/infer/inference_dataset.sh
```

The test manifests provide reference and source utterance pairs. Their WAV paths must resolve to your local test-set audio before inference starts.

## Acknowledgements

This project builds on [F5-TTS](https://github.com/SWivid/F5-TTS) and [EZ-VC](https://arxiv.org/abs/2505.16691). Thanks to their authors and contributors.
