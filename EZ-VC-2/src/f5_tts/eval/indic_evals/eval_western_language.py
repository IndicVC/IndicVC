"""Evaluate western-language voice-conversion outputs with WER/CER or SIM."""

import argparse
import json
import multiprocessing as mp
import os
import sys
from importlib.resources import files

import jiwer
import numpy as np

# Keep the source checkout importable when this file is run directly.
sys.path.append(os.getcwd())

from f5_tts.eval.indic_evals.utils_eval import (
    get_western_language_test,
    run_asr_wer,
    run_sim,
    get_indic_language_test
) 

# Evaluate with Librispeech test-clean, ~3s prompt to generate 4-10s audio (the way of valle/voicebox evaluation)
 
import jiwer

rel_path = str(files("f5_tts").joinpath("../../"))


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--eval_task", type=str, default="wer", choices=["sim", "wer"])
    parser.add_argument("-l", "--lang", type=str, default="en")
    parser.add_argument("-t", "--eval_ground_truth", action="store_true")
    parser.add_argument("-g", "--gen_wav_dir", type=str, required=True)
    parser.add_argument("-p", "--ground_truth_wav_path", type=str, required=True)
    parser.add_argument("-m", "--metalst", type=str, required=True)
    parser.add_argument("-n", "--gpu_nums", type=int, default=8, help="Number of GPUs to use")
    parser.add_argument("--local", action="store_true", help="Use local custom checkpoint directory")
    parser.add_argument("--wavlm_ckpt", default=os.environ.get("WAVLM_CKPT"), help="WavLM checkpoint for SIM")
    return parser.parse_args()


def main():
    args = get_args()
    eval_task = args.eval_task
    lang = args.lang
    ground_truth_wav_path = args.ground_truth_wav_path   
    gen_wav_dir = args.gen_wav_dir
    eval_ground_truth = args.eval_ground_truth
    metalst = args.metalst
    
     
    gpus =list(range(args.gpu_nums))  
   
    test_set = get_western_language_test(metalst, gen_wav_dir, gpus, ground_truth_wav_path, eval_ground_truth = eval_ground_truth)  # eval ground truth
 

    local = args.local
    if local:  # use local custom checkpoint dir
        asr_ckpt_dir = "../checkpoints/Systran/faster-whisper-large-v3"
    else:
        asr_ckpt_dir = ""  # auto download to cache dir
    wavlm_ckpt_dir = args.wavlm_ckpt
    if eval_task == "sim" and not wavlm_ckpt_dir:
        raise ValueError("Set --wavlm_ckpt or WAVLM_CKPT for SIM evaluation")

    # --------------------------------------------------------------------------

    full_results = []
    metrics = []
     
       
    if eval_task == "wer":
        with mp.Pool(processes=len(gpus)) as pool:
            args = [(rank, lang, sub_test_set, asr_ckpt_dir)
                    for rank, sub_test_set in test_set]

            results = pool.map(run_asr_wer, args)

        full_results, all_refs, all_hyps = [], [], []

        for wer_results, refs, hyps in results:
            full_results.extend(wer_results)
            all_refs.extend(refs)
            all_hyps.extend(hyps)
       # print(all_refs, all_hyps)
        wer = 100 * jiwer.wer(all_refs, all_hyps)
        cer = 100 * jiwer.cer(all_refs, all_hyps)
        metric = wer

        result_path = f"{gen_wav_dir}/_{eval_task}_results.jsonl"

        with open(result_path, "w") as f:
            for line in full_results:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

            f.write(f"\nWER: {wer:.3f}\n")
            f.write(f"CER: {cer:.3f}\n")

        print(f"WER: {wer:.3f} | CER: {cer:.3f} | N={len(all_refs)}")

    elif eval_task == "sim":
        with mp.Pool(processes=len(gpus)) as pool:
            args = [(rank, sub_test_set, wavlm_ckpt_dir)
                    for rank, sub_test_set in test_set]

            results = pool.map(run_sim, args)

        for r in results:
            full_results.extend(r)

        result_path = f"{gen_wav_dir}/_{eval_task}_results.jsonl"

        with open(result_path, "w") as f:
            for line in full_results:
                metrics.append(line[eval_task])
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

            metric = round(np.mean(metrics), 5)
            f.write(f"\n{eval_task.upper()}: {metric}\n")


    else:
        raise ValueError(f"Unknown metric type: {eval_task}")

    print(f"\nTotal {len(all_refs) if eval_task == 'wer' else len(metrics)} samples")
    print(f"{eval_task.upper()}: {metric:.3f}")
    print(f"{eval_task.upper()} results saved to {result_path}")
    
  
if __name__ == "__main__":
    main()
