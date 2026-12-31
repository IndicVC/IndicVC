# Evaluation

Run these commands from the `EZ-VC-2` project root after installing the project and its evaluation dependencies:

```bash
pip install -e '.[eval]'
```

The evaluation scripts live in `src/f5_tts/eval/indic_evals/`. They report word error rate (WER), character error rate (CER), speaker similarity (SIM), and UTMOS. WER/CER use an ASR model; SIM uses a WavLM speaker model. Results are written to `_wer_results.jsonl`, `_sim_results.jsonl`, and `_utmos_results.jsonl` in the generated WAV directory.

## Prepare the inputs

The Indic and Common Voice shell scripts find manifests under the sibling `IndicVC/eval_datasets` directory by default:

```text
IndicVC/
├── EZ-VC-2/
└── eval_datasets/
    ├── mono_lingual_cross_speaker/<language>/test_set.lst
    ├── mono_lingual_cross_speaker_ivr_only/<language>/test_set.lst
    ├── kathbath/<language>/test_set.lst
    └── common-voices/<language>/test_set.lst
```

The Indic sets also need `test_set_wav.scp` next to each `test_set.lst`. Each `.lst` row contains `ref_utt`, `ref_dur`, `ref_text`, `gen_utt`, `gen_dur`, and `gen_text`, separated by tabs. The generated directory must contain `<gen_utt>.wav` for every row. The reference utterance's audio path comes from `test_set_wav.scp`. SIM compares that reference audio with the generated audio. Use the same manifests that were used for inference so the pairs match.

Set `EVAL_DATASETS_ROOT` if your manifests are elsewhere. Manifests may themselves contain absolute WAV paths; verify those paths after moving the dataset.

## Evaluation model checkpoints (F5-TTS protocol)

To follow the F5-TTS evaluation protocol, use the same evaluation models listed in its evaluation README when comparing results:

1. Chinese ASR: [Paraformer-zh](https://huggingface.co/funasr/paraformer-zh).
2. English ASR: [Faster-Whisper large-v3](https://huggingface.co/Systran/faster-whisper-large-v3).
3. Speaker SIM: [F5-TTS WavLM checkpoint on Google Drive](https://drive.google.com/file/d/1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP/view).

Download the WavLM file from that Drive link in your browser, or use `gdown`:

```bash
python -m pip install gdown
mkdir -p checkpoints/UniSpeech
gdown --fuzzy 'https://drive.google.com/file/d/1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP/view' \
  -O checkpoints/UniSpeech/wavlm_large_finetune.pth
```

Point SIM at the downloaded file. The shell scripts inherit `WAVLM_CKPT`; individual Python evaluators also accept `--wavlm_ckpt`. This is the speaker-model checkpoint expected by the F5-TTS SIM evaluator, so use this same file when comparing SIM scores.

```bash
export WAVLM_CKPT="$(pwd)/checkpoints/UniSpeech/wavlm_large_finetune.pth"
export GPU_NUMS=1
```

WER uses Faster Whisper by default. `--local` uses the local ASR checkpoint path configured in the Python evaluator. UTMOS loads its predictor through `torch.hub`.

## Indic languages

The generated root must contain one subdirectory per language (`telugu`, `tamil`, `hindi`, `punjabi`, `bengali`). Each command runs WER, SIM, then UTMOS for all five languages:

```bash
bash src/f5_tts/eval/indic_evals/eval_indic_languages.sh mono /path/to/generated/mono
bash src/f5_tts/eval/indic_evals/eval_indic_languages.sh ivr /path/to/generated/ivr
bash src/f5_tts/eval/indic_evals/eval_indic_languages.sh kathbath /path/to/generated/kathbath
```

`cross` expects `eval_datasets/indic_to_indic/<direction>/test_set.lst` and `test_set_wav.scp`, plus generated subdirectories named `telugu_to_hindi`, `tamil_to_bengali`, and `bengali_to_punjabi`. Supply those manifests first; they are not bundled here.

## French, Dutch, and German

The generated root needs `fr/`, `nl/`, and `de/` subdirectories. The reference WAV root needs `fr/wavs/`, `nl/wavs/`, and `de/wavs/` with files named `<ref_utt>.wav`.

```bash
bash src/f5_tts/eval/indic_evals/eval_latin_languages.sh \
  /path/to/generated/common-voices /path/to/reference/common-voices
```

## English

Pass the generated WAV directory, reference audio location, and the matching metadata list. LibriSpeech expects the normal `test-clean/<speaker>/<chapter>/<utt>.wav` tree. LibriTTS expects a `test_set_wav.scp` file. Seed-TTS expects its `meta.lst` file and does not use a separate reference root argument.

```bash
bash src/f5_tts/eval/indic_evals/english.sh librispeech \
  /path/to/generated/librispeech /path/to/LibriSpeech/test-clean \
  /path/to/librispeech/test_set.lst

bash src/f5_tts/eval/indic_evals/english.sh libritts \
  /path/to/generated/libritts /path/to/libritts/test_set_wav.scp \
  /path/to/libritts/test_set.lst

bash src/f5_tts/eval/indic_evals/english.sh seedtts \
  /path/to/generated/seedtts - /path/to/seedtts/meta.lst
```

The LibriSpeech and Seed-TTS manifests are not bundled in `eval_datasets`; provide your own downloaded test sets. If you need only one metric, run the corresponding Python evaluator directly with `-e wer` or `-e sim`. Use `-p` for the reference root or WAV SCP and `-m` for the metadata list. For UTMOS, run `python src/f5_tts/eval/indic_evals/eval_utmos.py --audio_dir /path/to/generated/wavs`.
