"""Speech to units converter.

Converts audio vector to semantic units using XEUS SSL model and KMeans clusters

Usage:
    python utils/speech2units.py
    --test_list test.jsonl
    --output path/to/output/folder
    --num_units 2000

Test list format (JSONL, one JSON object per line):
    Required fields: "id", "audio", "ref_audio" 
    Optional:        "text", "ref_text"
"""

import argparse
import logging
import os
import signal
import time
import traceback
from typing import List, Optional, Tuple

import torch
from tqdm import tqdm

from omnivoice.models.omnivoice import OmniVoice
import soundfile as sf

from omnivoice.utils.audio import load_audio, get_xeus_units
from omnivoice.utils.data_utils import read_test_list
from omnivoice.utils.duration import RuleDurationEstimator


worker_model = None
SAMPLING_RATE = 24000
km_model = None

def get_parser():
    parser = argparse.ArgumentParser(description="Speech to units converter")
    parser.add_argument(
        "--test_list",
        type=str,
        help="Test list containing json test objects with id, text, audio, ref_text, ref_Audio",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save speech2units jsonl file",
    )
    parser.add_argument(
            "--num_units",
            type=int,
            default=2000,
            help="KMeans cluster size",
        )
    return parser

def main():
    formatter = "%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s"
    logging.basicConfig(format=formatter, level=logging.INFO, force=True)

    args = get_parser().parse_args()
    os.makedirs(args.output, exist_ok=True)

    samples_raw = read_test_list(args.test_list)
    save_names = []
    ref_texts = []
    ref_audio_paths = []
    audio_paths = []
    texts = []

    if args.num_units==500:
        km_model = /path-to/OmniVoice/examples/config/kmeans/kmeans_500.pkl
    else:
        km_model = /path-to/OmniVoice/examples/config/kmeans/kmeans_2000.pkl

    for sample in samples_raw:
        save_name, ref_text, ref_audio_path, text, audio_path, lang_id, dur, spd, instruct = sample
        
        save_names.append(save_name)
        if gen_kwargs.get("omnivc"):
            text = get_xeus_units(audio_path, km_model)
            ref_text = get_xeus_units(ref_audio_path, km_model)
        ref_texts.append(ref_text)
        ref_audio_paths.append(ref_audio_path)
        audio_paths.append(audio_path)
        texts.append(text)

    with open(os.path(args.output,"s2u_test.jsonl"),"w") as f:
        for id, ref_text, ref_audio_path, text, audio_path in zip(save_names, ref_texts, ref_audio_paths, texts, audio_paths):
            f.write({"id":id, "ref_text":ref_text, "ref_audio":ref_audio_path, "text":text, "audio":audio_path})

    

    logging.info(f"Done! Saving file s2u_test.jsonl to: {output}")


if __name__ == "__main__":
    main()