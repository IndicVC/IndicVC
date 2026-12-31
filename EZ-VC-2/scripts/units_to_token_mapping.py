import os
 

input_file = "path/units_uc"
distinct_tokens_file = "EZ-VC-2/kmeans/unicode_token_mapping.txt"
output_file = "path/text"

# make sure output dir exists
os.makedirs(os.path.dirname(output_file), exist_ok=True)

# -----------------------------
# 1. Load unit → character mapping from token list
unit2char = {}
with open(distinct_tokens_file, "r", encoding="utf-8") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) >= 2:
            unit2char[parts[0]] = parts[1]  # "0" -> "一"

print(f"Loaded {len(unit2char)} tokens from distinct token list.")

# -----------------------------
# 2. Read input and convert units to characters
with open(input_file, "r", encoding="utf-8") as fin, open(output_file, "w", encoding="utf-8") as fout:
    for line in fin:
        parts = line.strip().split()
        if not parts:
            continue
        utt_id = parts[0]
        units = parts[1:]
        try:
            mapped = [unit2char[u] for u in units]
        except KeyError as e:
            raise KeyError(f" Unit {e} not found in token mapping file!")
        fout.write(utt_id + " " + "".join(mapped) + "\n")

print(f"Successfully saved converted file → {output_file}")

