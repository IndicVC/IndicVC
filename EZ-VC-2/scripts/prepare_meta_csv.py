
import os
            
# Replace these with paths to your files before running the script.
wav_scp = "/path/to/wav.scp"
units_scp = "/path/to/units/train/text"
output_csv = "/path/to/output/metadata.csv"

# load wav paths
wav_dict = {}

with open(wav_scp, "r", encoding="utf-8") as f:
    for line in f:
        utt, path = line.strip().split(maxsplit=1)
        wav_dict[utt] = path

# load units
units_dict = {}

with open(units_scp, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split(maxsplit=1)

        if len(parts) < 2:
            continue

        utt, units = parts
        units_dict[utt] = units

# write metadata
with open(output_csv, "w", encoding="utf-8") as f:

    f.write("audio_file|text\n")

    for utt in sorted(wav_dict):

        if utt not in units_dict:
            continue

        wav_path = wav_dict[utt]
        text = units_dict[utt]

        # keep original full path
        f.write(f"{wav_path}|{text}\n")

print("✅ metadata.csv created")
