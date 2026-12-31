"""Convert one source WAV to the voice of one reference WAV.

All model and unit-extraction file paths are supplied on the command line.
"""

import argparse
import os
from pathlib import Path
import sys
import tempfile


# Import the code from this checkout, not another installed F5-TTS package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_wav", type=Path, help="Voice to imitate")
    parser.add_argument("source_wav", type=Path, help="Speech content to convert")
    parser.add_argument("output_wav", type=Path, help="Where to save the converted audio")
    parser.add_argument("--config_file", type=Path, required=True)
    parser.add_argument("--ckpt_file", type=Path, required=True)
    parser.add_argument("--vocab_file", type=Path, required=True)
    parser.add_argument("--km_path", type=Path, required=True)
    parser.add_argument("--xeus_config_file", type=Path, required=True)
    parser.add_argument("--xeus_ckpt_file", type=Path, required=True)
    parser.add_argument("--token_map_file", type=Path, required=True)
    parser.add_argument("--xeus_layer", type=int, default=14)
    parser.add_argument("--vocoder_dir", type=Path, help="Local Vocos directory; uses the Hugging Face cache if omitted")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--device", default="cuda:0", help="Device after CUDA_VISIBLE_DEVICES mapping")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(), parser


def load_token_map(path):
    mapping = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            parts = line.strip().split()
            if len(parts) >= 2:
                mapping[parts[0]] = parts[1]
    if not mapping:
        raise ValueError(f"Empty token map: {path}")
    return mapping


def extract_units(audio_path, xeus, centers, center_norm, unit2char, device, layer):
    import librosa
    import numpy as np
    import torch

    samples, _ = librosa.load(str(audio_path), sr=16000)
    if len(samples) == 0:
        raise ValueError(f"Empty audio file: {audio_path}")
    if len(samples) < 1600:
        samples = np.pad(samples, (0, 1600 - len(samples)))

    waveform = torch.as_tensor(samples, dtype=torch.float32, device=device).unsqueeze(0)
    lengths = torch.tensor([len(samples)], dtype=torch.long, device=device)
    with torch.no_grad():
        outputs = xeus.encode(waveform, lengths, use_mask=False, use_final_output=False)
        features = outputs[0][layer].squeeze(0)
        distances = (
            features.pow(2).sum(1, keepdim=True)
            - 2 * torch.matmul(features, centers)
            + center_norm
        )
        unit_ids = distances.argmin(dim=1).tolist()

    text = "".join(unit2char[str(unit)] for unit in unit_ids)
    return "".join(char for index, char in enumerate(text)
                   if index == 0 or char != text[index - 1])


def main():
    args, parser = parse_args()
    for path in (args.reference_wav, args.source_wav, args.config_file,
                 args.ckpt_file, args.vocab_file, args.km_path,
                 args.xeus_config_file, args.xeus_ckpt_file, args.token_map_file):
        if not path.is_file():
            parser.error(f"File not found: {path}")
    if args.vocoder_dir is not None:
        for filename in ("config.yaml", "pytorch_model.bin"):
            if not (args.vocoder_dir / filename).is_file():
                parser.error(f"File not found: {args.vocoder_dir / filename}")
    if args.output_wav.suffix.lower() != ".wav":
        parser.error("output_wav must end in .wav")
    if args.output_wav.resolve() in (args.reference_wav.resolve(), args.source_wav.resolve()):
        parser.error("output_wav must differ from both input WAVs")
    if args.output_wav.exists() and not args.overwrite:
        parser.error(f"Output already exists: {args.output_wav} (pass --overwrite to replace it)")
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.xeus_layer < 0:
        parser.error("--xeus_layer must be nonnegative")

    import joblib
    import numpy as np
    import soundfile as sf
    import torch
    from hydra.utils import get_class
    from omegaconf import OmegaConf
    from espnet2.tasks.ssl import SSLTask

    from f5_tts.infer.utils_infer import (
        cfg_strength, cross_fade_duration, fix_duration, infer_process,
        load_model, load_vocoder, speed, sway_sampling_coef, target_rms,
    )
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select a visible GPU or pass --device cpu")

    config = OmegaConf.load(args.config_file)
    model_cls = get_class(f"f5_tts.model.{config.model.backbone}")
    xeus, _ = SSLTask.build_model_from_file(
        str(args.xeus_config_file), str(args.xeus_ckpt_file), args.device
    )
    xeus.eval()
    km_model = joblib.load(args.km_path)
    centers_np = km_model.cluster_centers_.transpose()
    center_norm_np = (centers_np ** 2).sum(0, keepdims=True)
    centers = torch.from_numpy(centers_np).to(args.device)
    center_norm = torch.from_numpy(center_norm_np).to(args.device)
    unit2char = load_token_map(args.token_map_file)
    vocoder = load_vocoder(
        vocoder_name="vocos", is_local=args.vocoder_dir is not None,
        local_path=str(args.vocoder_dir or ""), device=args.device,
    )
    model = load_model(
        model_cls, config.model.arch, str(args.ckpt_file),
        mel_spec_type="vocos", vocab_file=str(args.vocab_file),
        device=args.device, use_ema=False,
    )

    reference_units = extract_units(
        args.reference_wav, xeus, centers, center_norm, unit2char,
        args.device, args.xeus_layer,
    )
    source_units = extract_units(
        args.source_wav, xeus, centers, center_norm, unit2char,
        args.device, args.xeus_layer,
    )
    if not reference_units or not source_units:
        raise ValueError("XEUS extracted no units from an input WAV")

    audio, sample_rate, _ = infer_process(
        str(args.reference_wav), reference_units, source_units, model, vocoder,
        mel_spec_type="vocos", target_rms=target_rms,
        cross_fade_duration=cross_fade_duration, nfe_step=args.steps,
        cfg_strength=cfg_strength, sway_sampling_coef=sway_sampling_coef,
        speed=speed, fix_duration=fix_duration, device=args.device,
    )
    if audio is None or len(audio) == 0 or not np.all(np.isfinite(audio)):
        raise RuntimeError("Inference produced invalid audio")

    args.output_wav.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(suffix=".wav", dir=args.output_wav.parent)
    os.close(fd)
    try:
        sf.write(temporary, audio, sample_rate)
        os.replace(temporary, args.output_wav)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    print(f"Saved {args.output_wav} ({len(audio) / sample_rate:.2f}s, {sample_rate} Hz)")


if __name__ == "__main__":
    main()
