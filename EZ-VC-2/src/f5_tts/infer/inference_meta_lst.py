import re
import numpy as np
import soundfile as sf
from IPython.display import Audio as play
from cached_path import cached_path
from hydra.utils import get_class
from omegaconf import OmegaConf

import multiprocessing as mp
import torch
import os
import joblib
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def split_list(lst, n):
    return [lst[i::n] for i in range(n)]


from f5_tts.infer.utils_infer import (
    cfg_strength,
    cross_fade_duration,
    fix_duration,
    infer_process,
    load_model,
    load_vocoder,
    nfe_step,
    speed,
    sway_sampling_coef,
    target_rms,
)

from f5_tts.infer.utils_xeus import ApplyKmeans, load_xeus_model, extract_units

 
vocoder_name= "vocos"
 
import argparse

parser = argparse.ArgumentParser()

 
 
parser.add_argument("--config_file", type=str, required=True)
parser.add_argument("--ckpt_file", type=str, required=True)
parser.add_argument("--vocab_file", type=str, required=True)
parser.add_argument("--km_path", type=str, required=True)
parser.add_argument("--test_data_file", type=str, required=True)
parser.add_argument("--test_wav_scp", type=str, required=True)
parser.add_argument("--output_dir", type=str, required=True)

args = parser.parse_args()

config_file = args.config_file
ckpt_file = args.ckpt_file
vocab_file = args.vocab_file
km_path = args.km_path
test_data_file = args.test_data_file
test_wav_scp = args.test_wav_scp
output_dir = args.output_dir

km_model = joblib.load(km_path)
os.makedirs(output_dir, exist_ok=True)


# load TTS model

model_cfg = OmegaConf.load(config_file)
model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
model_arc = model_cfg.model.arch


# inference process

def infer(ref_audio, ref_text, gen_text: str, spd: float = speed, nfe: int = nfe_step, vocoder=None,ema_model=None, device="cuda" ):

    generated_audio_segments = []
    reg1 = r"(?=\[\w+\])"
    chunks = re.split(reg1, gen_text)
    reg2 = r"\[(\w+)\]"
    for text in chunks:
        text = re.sub(reg2, "", text)
        gen_text_ = text.strip()

        audio_segment, final_sample_rate, spectrogram = infer_process(
            ref_audio,
            ref_text,
            gen_text_,
            ema_model,
            vocoder,
            mel_spec_type=vocoder_name,
            target_rms=target_rms,
            cross_fade_duration=cross_fade_duration,
            nfe_step=nfe,
            cfg_strength=cfg_strength,
            sway_sampling_coef=sway_sampling_coef,
            speed=spd,
            fix_duration=fix_duration,
            device=device,
        )
        generated_audio_segments.append(audio_segment)


    if generated_audio_segments:
        return np.concatenate(generated_audio_segments), final_sample_rate, spectrogram
    else:
        print("No audio segments generated.")
        return None, None, None
    
    
 
  
os.makedirs(output_dir, exist_ok=True)

#  LOAD WAV SC 
wav_scp = {}
with open(test_wav_scp, "r") as f:
    for line in f:
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            utt_id, path = parts
            wav_scp[utt_id] = path
            

 
def generate_worker(gpu_id, lines, wav_scp):
    torch.cuda.set_device(gpu_id)
    device = f"cuda:{gpu_id}"

    failed_list = f"failed_gpu{gpu_id}.txt"

    print(f"[GPU {gpu_id}] Loading model...")

    xeus_model = load_xeus_model(device).eval()
    apply_kmeans = ApplyKmeans(km_model, device)

    vocoder = load_vocoder(vocoder_name=vocoder_name, device=device)

    ema_model = load_model(
        model_cls,
        model_arc,
        ckpt_file,
        mel_spec_type=vocoder_name,
        vocab_file=vocab_file,
        device=device,
        use_ema=False,
    )

        
    for line in lines:
        try:
            cols = line.strip().split("\t")
            if len(cols) < 6:
                continue

            ref_utt, _, ref_text, gen_utt, _, gen_text = cols
            # ref_text = ref_text.lower()
            # gen_text = gen_text.lower()
            
            out_path = os.path.join(output_dir, f"{gen_utt}.wav")
            if os.path.exists(out_path):
                 
                if os.path.getsize(out_path) > 1000:  # 1KB safety threshold
                    print(f"[GPU {device}] ⏭ Skipping {gen_utt} (already exists)")
                    continue
                else:
                    print(f"[GPU {device}] ⚠ Found corrupted file, regenerating {gen_utt}")
                
            ref_audio = wav_scp.get(ref_utt)
            if not ref_audio:
                raise RuntimeError(f"Missing ref audio: {ref_utt}")
            
            src_path= wav_scp.get(gen_utt)
               
            if not src_path:
                raise RuntimeError(f"Missing ref audio: {ref_utt}")
            
    
            
            ref_text = extract_units(ref_audio, xeus_model, apply_kmeans, device)
            src_text = extract_units(src_path, xeus_model, apply_kmeans, device)
            
            audio_segment, final_sr, _ = infer( ref_audio, ref_text, src_text, spd=1.0,  nfe=12,vocoder=vocoder, ema_model=ema_model)

            # Safety checks
            if audio_segment is None or len(audio_segment) == 0:
                raise RuntimeError("Empty audio output")

            
            sf.write(out_path, audio_segment, final_sr)

        except Exception as e:
            print(f"[GPU {gpu_id}] ❌ Failed {gen_utt}: {e}")
            with open(failed_list, "a") as f:
                f.write(gen_utt + "\n")
            continue

    print(f"[GPU {gpu_id}] Done. Failures logged in {failed_list}")

def main():
    num_gpus = torch.cuda.device_count()
    gpu_ids = list(range(num_gpus))
    print(f"Using {num_gpus} GPUs")

    with open(test_data_file) as f:
        lines = [l for l in f if l.strip()]

    chunks = split_list(lines, num_gpus)

    procs = []
      
    for rank, gpu_id in enumerate(gpu_ids):
        p = mp.Process(
            target=generate_worker,
            args=(gpu_id, chunks[rank], wav_scp),
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
        
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
