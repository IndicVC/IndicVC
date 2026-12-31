import argparse
import logging
import multiprocessing as mp
import os
import re
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from omnivoice.eval.utils import load_eval_waveform
from omnivoice.eval.wer.common import process_one
from omnivoice.utils.data_utils import read_test_list

# --- Global variables for worker processes ---
worker_pipe = None
worker_device = None

def get_parser():
    parser = argparse.ArgumentParser(
        description="Computes WER with Indic-Conformer-based ASR model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--wav-path",
        type=str,
        required=True,
        help="Path to the directory containing speech files.",
    )
    parser.add_argument(
        "--extension",
        type=str,
        default="wav",
        help="Extension of the speech files. Default: wav",
    )
    parser.add_argument(
        "--decode-path",
        type=str,
        default=None,
        help="Path to the output file where WER information will be saved. "
        "If not provided, results are only printed to console.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Local path of our evaluation model repository."
        "Download from https://huggingface.co/k2-fsa/TTS_eval_models."
        "Will use 'tts_eval_models/wer/hubert-large-ls960-ft/'"
        " in this script",
    )
    parser.add_argument(
        "--test-list",
        type=str,
        default="transcript.jsonl",
        help="path of the JSONL test list. Each line is a JSON object "
        "with fields: id, text, ref_audio, ref_text, language_id, language_name.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for decoding with the Hugging Face pipeline.",
    )
    parser.add_argument(
        "--nj-per-gpu", type=int, default=3, help="Number of workers per GPU."
    )
    return parser

def process_init(rank_queue, model_dir):
    global worker_pipe, worker_device

    torch.set_num_threads(2)

    try:
        rank = rank_queue.get(timeout=10)
    except Exception:
        raise("Failed to get GPU rank from queue.")

    assert torch.cuda.is_available(), "CUDA is required but not available."
    worker_device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(rank)

    try:
        worker_pipe = load_indic_conformer(model_dir, worker_device)
    except Exception as e:
        raise(e)

def load_indic_conformer(model_dir, device):
    # model_path = os.path.join(model_dir, "ai4bharat/indic-conformer-600m-multilingual")
    # if not os.path.exists(model_path):
    #     print(f"Error loading model: {model_path}")
    #     return None

    import transformers
    from transformers import AutoModel
    
    pipe = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True)
    return pipe

def post_process(text: str):
    NUKTA = '\u093C'
    BYTE_ORDER_MARK='\uFEFF'
    BYTE_ORDER_MARK_2='\uFFFE'
    WORD_JOINER='\u2060'
    SOFT_HYPHEN='\u00AD'

    ZERO_WIDTH_SPACE='\u200B'
    NO_BREAK_SPACE='\u00A0'

    ZERO_WIDTH_NON_JOINER='\u200C'
    ZERO_WIDTH_JOINER='\u200D'
    text=text.replace('\u0972','\u090f')

    # decomposing Nukta based composite characters
    text=text.replace('\u0929','\u0928'+NUKTA)
    text=text.replace('\u0931','\u0930'+NUKTA)
    text=text.replace('\u0934','\u0933'+NUKTA)
    text=text.replace('\u0958','\u0915'+NUKTA)
    text=text.replace('\u0959','\u0916'+NUKTA)
    text=text.replace('\u095A','\u0917'+NUKTA)
    text=text.replace('\u095B','\u091C'+NUKTA)
    text=text.replace('\u095C','\u0921'+NUKTA)
    text=text.replace('\u095D','\u0922'+NUKTA)
    text=text.replace('\u095E','\u092B'+NUKTA)
    text=text.replace('\u095F','\u092F'+NUKTA)

    
    text=text.replace(NUKTA,'')

    # replace pipe character for poorna virama 
    text=text.replace('\u007c','\u0964')

    # correct visarga 
    text=re.sub(r'([\u0900-\u097f]):','\\1\u0903',text)

    text=text.replace(BYTE_ORDER_MARK,'')
    text=text.replace(BYTE_ORDER_MARK_2,'')
    text=text.replace(WORD_JOINER,'')
    text=text.replace(SOFT_HYPHEN,'')

    text=text.replace(ZERO_WIDTH_SPACE,' ') # ??
    text=text.replace(NO_BREAK_SPACE,' ')

    text=text.replace(ZERO_WIDTH_NON_JOINER, '')
    text=text.replace(ZERO_WIDTH_JOINER,'')
    
    text=text.replace(BYTE_ORDER_MARK,'')
    text=text.replace('„', r'"')
    text=text.replace('“', r'"')
    text=text.replace('”', r'"')
    text=text.replace('-', r'-')
    text=text.replace('—', r' - ')
    text=text.replace('´', r"'")
    text=text.replace('‘', r"'")
    text=text.replace('‚', r"'")
    text=text.replace('’', r"'")
    text=text.replace("''", r'"')
    text=text.replace('´´', r'"')
    text=text.replace('…', r'...')

    return text

def run_eval_worker(data_chunk, batch_size):
    global worker_pipe

    metrics_buffer = []
    try:
        dataset = [
            {
                "array": torch.from_numpy(load_eval_waveform(item["wav_path"], sample_rate=16000, return_numpy=True)),
                # "sampling_rate": 16000
                "gen_wav":item["wav_path"],
                "truth":item["truth_text"]
            }
            for item in data_chunk
        ]
        # generate_kwargs = {"language":"english", "task":"transcribe"}
        # iterator = worker_pipe(dataset, generate_kwargs=generate_kwargs, batch_size=batch_size)

        for d in tqdm(dataset):
            gen_arr, gen_wav, truth = d.values()
            # print(f"{gen_arr}, {type(gen_arr)}")
            if gen_arr.ndim > 1:
                gen_arr = gen_arr.squeeze()  

            if gen_arr.ndim > 1:
                gen_arr = gen_arr[0]
            # print(gen_arr.shape)
            hypothesis = worker_pipe(gen_arr.unsqueeze(0), "hi", "rnnt")

            m = process_one(hypothesis, truth, post_process)
            m["wav_path"] = gen_wav
            metrics_buffer.append(m)

    except Exception:
            logging.error(f"Worker failed on chunk:\n{traceback.format_exc()}")
            return []
    
    return metrics_buffer

def main():
    parser = get_parser()
    args = parser.parse_args()

    logging.basicConfig(
        format="%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s",
        level=logging.INFO,
        force=True,
    )

    logging.info(f"Calculating WER for {args.wav_path}")

    data_list = []
    samples = read_test_list(args.test_list)
    for s in samples:
        wav_full_path = str(Path(args.wav_path) / (s["id"] + "." + args.extension))
        if not os.path.exists(wav_full_path):
            logging.warning(f"File missing: {wav_full_path}")
            continue
        data_list.append(
            {
                "wav_path": wav_full_path,
                "truth_text": s["text"],
            }
        )
    total_files = len(data_list)

    num_gpus = torch.cuda.device_count()
    assert num_gpus > 0, "No GPU found. GPU is required."
    total_workers = num_gpus * args.nj_per_gpu

    mp.set_start_method("spawn", force=True)
    manager = mp.Manager()
    rank_queue = manager.Queue()

    for _ in range(args.nj_per_gpu):
        for rank in range(num_gpus):
            rank_queue.put(rank)

    chunk_size = max(1, args.batch_size)
    tasks = [data_list[i : i + chunk_size] for i in range(0, total_files, chunk_size)]

    logging.info(
        f"Split data into {len(tasks)} chunks (size ~{chunk_size}). "
        f"Spawning {total_workers} workers."
    )

    results = []

    with ProcessPoolExecutor(
        max_workers=total_workers,
        initializer=process_init,
        initargs=(rank_queue, args.model_dir),
    ) as executor:
        futures = []
        for chunk in tasks:
            futures.append(executor.submit(run_eval_worker, chunk, args.batch_size))

        with tqdm(total=total_files, desc="Eval Progress", dynamic_ncols=True) as pbar:
            for future in as_completed(futures):
                chunk_metrics = future.result()
                results.extend(chunk_metrics)
                pbar.update(len(chunk_metrics))

    wers, inses, deles, subses = [], [], [], []
    word_nums = 0

    fout = None
    if args.decode_path:
        os.makedirs(os.path.dirname(args.decode_path), exist_ok=True)
        fout = open(args.decode_path, "w", encoding="utf8")
        logging.info(f"Saving detailed WER results to: {args.decode_path}")
        fout.write(
            "Name\tWER\tTruth\tHypothesis\tInsertions\tDeletions\tSubstitutions\n"
        )

    for res in results:
        wers.append(float(res["wer"]))
        inses.append(float(res["insertions"]))
        deles.append(float(res["deletions"]))
        subses.append(float(res["substitutions"]))
        word_nums += res["word_num"]

        if fout:
            fout.write(
                f"{res['wav_path']}\t{res['wer']}\t{res['truth']}\t"
                f"{res['hypo']}\t{res['insertions']}\t{res['deletions']}\t"
                f"{res['substitutions']}\n"
            )

    wer_weighted = (
        round((np.sum(subses) + np.sum(deles) + np.sum(inses)) / word_nums * 100, 2)
        if word_nums > 0
        else float("nan")
    )

    inse_sum = np.sum(inses)
    dele_sum = np.sum(deles)
    subs_sum = np.sum(subses)

    print("-" * 50)
    logging.info(f"Processed {len(results)}/{total_files} files.")
    wer_info = f"WER: {wer_weighted}%"
    detailed_info = (
        f"Errors: {inse_sum} ins, {dele_sum} del, {subs_sum} sub / {word_nums} words"
    )
    logging.info(wer_info)
    logging.info(detailed_info)
    print("-" * 50)

    if fout:
        fout.write(wer_info + "\n" + detailed_info + "\n")
        fout.close()


if __name__ == "__main__":
    main()
    

