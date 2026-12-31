#!/usr/bin/env bash

# Extract and save Xeus features for K-means training.

python dump_features.py \
    --data_path path/espnet_format \
    --model_class xeus \
    --model_path  EZ-VC-2/src/f5_tts/infer/xeus \
    --layer 14 \
    --outdir path/xeus/14th/ \
    --ngpu 8


# Train Kmeans
python train_kmeans.py \
    --outdir  path/Kmeans \
    --features path/xeus/14th/kmeans_features.npy


# Extract Units
python extract_units.py \
    --data_path  Indic/espnet_data \
    --model_class xeus \
    --model_path  EZ-VC-2/src/f5_tts/infer/xeus \
    --kmeans_model EZ-VC-2/kmeans/kmeans_2000.pkl \
    --layer 14 \
    --outdir  path_outputs/xeus/extract_units/UNITS_2000/ \
    --ngpu 8


# Map the numeric IDs in units_uc to Unicode tokens.
# Set input_file, distinct_tokens_file, and output_file in this script first.
python units_to_token_mapping.py
