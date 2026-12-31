import json
import joblib
import torch
import librosa
from cached_path import cached_path
from espnet2.tasks.ssl import SSLTask
import numpy as np

xeus_path = str(cached_path(f"hf://espnet/xeus/model/xeus_checkpoint_old.pth"))

 config_path= "./infer/xeus/config.yaml"

distinct_tokens_file="./kmeans/unicode_token_mapping.txt"

# 1. Load unit → character mapping from token list
unit2char = {}
with open(distinct_tokens_file, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            unit2char[parts[0]] = parts[1]  

print(f"Loaded {len(unit2char)} tokens from distinct token list.")


class ApplyKmeans:
    def __init__(self, km_model, device):
        self.km_model = km_model
        self.C_np = self.km_model.cluster_centers_.transpose()
        self.Cnorm_np = (self.C_np ** 2).sum(0, keepdims=True)
        self.device = device

        self.C = torch.from_numpy(self.C_np).to(device)
        self.Cnorm = torch.from_numpy(self.Cnorm_np).to(device)

    def __call__(self, x):
        x = x.to(self.device)
        dist = (
            x.pow(2).sum(1, keepdim=True)
            - 2 * torch.matmul(x, self.C)
            + self.Cnorm
        )
        return dist.argmin(dim=1).cpu().numpy()

# apply_kmeans = ApplyKmeans(device)

# Load XEUS model from checkpoint
def load_xeus_model(device):
    xeus_model, _ = SSLTask.build_model_from_file(
        config_path,
        xeus_path,
        device,
        )
    return xeus_model

def deduplicate_units(units):
    if not units:
        return ""
    deduplicated_sequence = [units[0]]
    for unit in units[1:]:
        if unit != deduplicated_sequence[-1]:
            deduplicated_sequence.append(unit)
    # Convert to string
    deduplicated_sequence = ''.join([str(unit) for unit in deduplicated_sequence])
    return deduplicated_sequence

 

def extract_units(audio_path, xeus_model, apply_kmeans, device):

    audio_array, _ = librosa.load(audio_path, sr=16000)

    # Pad extremely short audio to 100 ms
    min_samples = 1600

    if len(audio_array) == 0:
        raise ValueError(f"Empty audio file: {audio_path}")

    if len(audio_array) < min_samples:

        print(f"Padding short audio: {audio_path} | Original duration: {len(audio_array)/16000:.4f}s", flush=True  )

        audio_array = np.pad(
            audio_array,
            (0, min_samples - len(audio_array)),
            mode="constant"
        )

    wav_lengths = torch.tensor([len(audio_array)],dtype=torch.long,  device=device)

    wav_tensor = torch.as_tensor( audio_array, dtype=torch.float32, device=device  ).unsqueeze(0)

    with torch.no_grad():
        outputs = xeus_model.encode(
            wav_tensor,
            wav_lengths,
            use_mask=False,
            use_final_output=False  )

    features = outputs[0][14].squeeze(0)
    units = apply_kmeans(features).tolist()
    unit_string = "".join( [unit2char[str(unit)] for unit in units])

    return deduplicate_units(unit_string)