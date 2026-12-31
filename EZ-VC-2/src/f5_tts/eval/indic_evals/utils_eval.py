import math
import os
import random
import string
from pathlib import Path

import torch
import torch.nn.functional as F
import torchaudio
from tqdm import tqdm

from f5_tts.eval.ecapa_tdnn import ECAPA_TDNN_SMALL
from f5_tts.model.modules import MelSpec
from f5_tts.model.utils import convert_char_to_pinyin
 

 

def load_wavscp(wavscp):
    utt2wav = {}

    with open(wavscp) as f:
        for line in f:
            parts = line.strip().split(maxsplit=1)

            if len(parts) != 2:
                print(f"Skipping bad line in wav.scp: {line.strip()}")
                continue

            utt, path = parts
            utt2wav[utt] = path

    return utt2wav


def get_indic_language_test(metalst, gen_wav_dir, gpus, wavscp, eval_ground_truth=False):

    utt2wav = load_wavscp(wavscp)

    with open(metalst) as f:
        lines = f.readlines()

    test_set_ = []

    for line in tqdm(lines):
        ref_utt, ref_dur, ref_txt, gen_utt, gen_dur, gen_txt = line.strip().split("\t")

        # generated wav
        if eval_ground_truth:
           
            gen_wav = utt2wav.get(gen_utt)
        else:
            gen_wav = os.path.join(gen_wav_dir, gen_utt + ".wav")  # + "_gen_" + gen_utt
           
      
            if not os.path.exists(gen_wav):
                raise FileNotFoundError(f"Generated wav not found: {gen_utt}")

        # reference wav
        ref_wav = utt2wav.get(ref_utt)  #
        #ref_wav=utt2wav.get(gen_utt)
        if ref_wav is None:
            raise ValueError(f"Reference wav not found in wav.scp: {ref_utt}")
        
        test_set_.append((gen_wav, ref_wav, gen_txt))

    num_jobs = len(gpus)

    if num_jobs == 1:
        return [(gpus[0], test_set_)]

    wav_per_job = len(test_set_) // num_jobs + 1

    test_set = []
    for i in range(num_jobs):
        test_set.append((gpus[i], test_set_[i * wav_per_job : (i + 1) * wav_per_job]))

    return test_set


def get_seed_tts_test(metalst, gen_wav_dir, gpus):
    f = open(metalst)
    lines = f.readlines()
    f.close()

    test_set_ = []
    for line in tqdm(lines):
        
        if len(line.strip().split("|")) == 5:
            utt, prompt_text, prompt_wav, gt_text, gt_wav = line.strip().split("|")
    
        elif len(line.strip().split("|")) == 4:
            utt, prompt_text, prompt_wav, gt_text = line.strip().split("|")

        if not os.path.exists(os.path.join(gen_wav_dir, utt + ".wav")):
            continue
        gen_wav =  os.path.join(gen_wav_dir, utt + ".wav")
        if not os.path.isabs(prompt_wav):
            prompt_wav = os.path.join(os.path.dirname(metalst), prompt_wav)
        
        test_set_.append((gen_wav, prompt_wav, gt_text))

    num_jobs = len(gpus)
    if num_jobs == 1:
        return [(gpus[0], test_set_)]

    wav_per_job = len(test_set_) // num_jobs + 1
    test_set = []
    for i in range(num_jobs):
        test_set.append((gpus[i], test_set_[i * wav_per_job : (i + 1) * wav_per_job]))

    return test_set



# def get_librispeech_test(metalst, gen_wav_dir, gpus, librispeech_test_clean_path, eval_ground_truth=False):
#     f = open(metalst)
#     lines = f.readlines()
#     f.close()

#     test_set_ = []
#     for line in tqdm(lines):
#         ref_utt, ref_dur, ref_txt, gen_utt, gen_dur, gen_txt = line.strip().split("\t")

#         if eval_ground_truth:
#             gen_spk_id, gen_chaptr_id, _ = gen_utt.split("-")
#             gen_wav = os.path.join(librispeech_test_clean_path, gen_spk_id, gen_chaptr_id, gen_utt + ".wav")
            
#         else:
            
#             if not os.path.exists(os.path.join(gen_wav_dir, gen_utt + ".wav")):
#                 raise FileNotFoundError(f"Generated wav not found: {gen_utt}")
#             gen_wav = os.path.join(gen_wav_dir, gen_utt + ".wav")

#         ref_spk_id, ref_chaptr_id, _ = ref_utt.split("-")
#         ref_wav = os.path.join(librispeech_test_clean_path, ref_spk_id, ref_chaptr_id, ref_utt + ".wav")
#         # gen_spk_id, gen_chaptr_id, _ = gen_utt.split("-")
#         # ref_wav = os.path.join(librispeech_test_clean_path, gen_spk_id, gen_chaptr_id, gen_utt + ".wav")
         
#         test_set_.append((gen_wav, ref_wav, gen_txt))

#     num_jobs = len(gpus)
     
#     if num_jobs == 1:
#         return [(gpus[0], test_set_)]

#     wav_per_job = len(test_set_) // num_jobs + 1
#     test_set = []
#     for i in range(num_jobs):
#         test_set.append((gpus[i], test_set_[i * wav_per_job : (i + 1) * wav_per_job]))

#     return test_set



def get_librispeech_test(metalst, gen_wav_dir, gpus, librispeech_test_clean_path, eval_ground_truth=False):
    f = open(metalst)
    lines = f.readlines()
    f.close()

    test_set_ = []
    for line in tqdm(lines):
        ref_utt, ref_dur, ref_txt, gen_utt, gen_dur, gen_txt = line.strip().split("\t")

        if eval_ground_truth:
            gen_spk_id, gen_chaptr_id, _ = gen_utt.split("-")
            #gen_spk_id, gen_chaptr_id, _,_= gen_utt.split("_")
            gen_wav = os.path.join(librispeech_test_clean_path, gen_spk_id, gen_chaptr_id, gen_utt + ".wav")
            
           
        else:
            
            if not os.path.exists(os.path.join(gen_wav_dir, gen_utt + ".wav")):
                raise FileNotFoundError(f"Generated wav not found: {gen_utt}")
            gen_wav = os.path.join(gen_wav_dir, gen_utt + ".wav")
        
        ref_spk_id, ref_chaptr_id, _ = ref_utt.split("-")
        #ref_spk_id, ref_chaptr_id, _,_ = ref_utt.split("_")
       
    
        ref_wav = os.path.join(librispeech_test_clean_path, ref_spk_id, ref_chaptr_id, ref_utt + ".wav")
         
        test_set_.append((gen_wav, ref_wav, gen_txt))

    num_jobs = len(gpus)
     
    if num_jobs == 1:
        return [(gpus[0], test_set_)]

    wav_per_job = len(test_set_) // num_jobs + 1
    test_set = []
    for i in range(num_jobs):
        test_set.append((gpus[i], test_set_[i * wav_per_job : (i + 1) * wav_per_job]))

    return test_set




def get_western_language_test(metalst, gen_wav_dir, gpus, gt_speech_test_clean_path, eval_ground_truth=False):
    f = open(metalst)
    lines = f.readlines()
    f.close()

    test_set_ = []
    for line in tqdm(lines):
        ref_utt, ref_dur, ref_txt, gen_utt, gen_dur, gen_txt = line.strip().split("\t")

        if eval_ground_truth:
            gen_wav = os.path.join(gt_speech_test_clean_path, gen_utt + ".wav")
        else:
             
            if not os.path.exists(os.path.join(gen_wav_dir, gen_utt + ".wav")):
                raise FileNotFoundError(f"Generated wav not found: {gen_utt}")
            gen_wav = os.path.join(gen_wav_dir, gen_utt + ".wav")

      
        ref_wav = os.path.join(gt_speech_test_clean_path, ref_utt + ".wav")
        test_set_.append((gen_wav, ref_wav, gen_txt))

    num_jobs = len(gpus)
    if num_jobs == 1:
        return [(gpus[0], test_set_)]

    wav_per_job = len(test_set_) // num_jobs + 1
    test_set = []
    for i in range(num_jobs):
        test_set.append((gpus[i], test_set_[i * wav_per_job : (i + 1) * wav_per_job]))

    return test_set


def load_conformer_model(lang, ckpt_dir=""):
    
    if lang == "en":
        from faster_whisper import WhisperModel
        model_size = "large-v3" if ckpt_dir == "" else ckpt_dir
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
        
      
    else: 
        from transformers import AutoModel
        model = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True)
        model = model.to("cuda")
    return model


def load_asr_model(lang, ckpt_dir=""):
    if lang == "zh":
        from funasr import AutoModel

        model = AutoModel(
            model=os.path.join(ckpt_dir, "paraformer-zh"),
            disable_update=True,
        )  
        
    elif lang == "en":
      
        from faster_whisper import WhisperModel

        model_size = "large-v3" if ckpt_dir == "" else ckpt_dir
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
    else: 
        from faster_whisper import WhisperModel

        model_size = "large-v3" if ckpt_dir == "" else ckpt_dir
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
    return model


def run_asr_wer(args):
    rank, lang, test_set, ckpt_dir = args

    if lang == "zh":
        import zhconv

        torch.cuda.set_device(rank)
    elif lang == "en":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
        
        
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(rank)
       

    asr_model = load_asr_model(lang, ckpt_dir=ckpt_dir)

    from zhon.hanzi import punctuation

    punctuation_all = punctuation + string.punctuation
    wer_results = []
    all_refs = []
    all_hyps = []
    
    import jiwer  
   
    for gen_wav, prompt_wav, truth in tqdm(test_set):
        if lang == "zh":
            res = asr_model.generate(input=gen_wav, batch_size_s=300, disable_pbar=True)
            hypo = res[0]["text"]
            hypo = zhconv.convert(hypo, "zh-cn")
        elif lang == "en":
           
            segments, _ = asr_model.transcribe(gen_wav, beam_size=5, language="en")  #change for english
            hypo = ""
            for segment in segments:
                hypo = hypo + " " + segment.text
                
        else : 
             
            segments, _ = asr_model.transcribe(gen_wav, beam_size=5, language=lang)  #change for english 
            hypo = ""
            for segment in segments:
                hypo = hypo + " " + segment.text

        raw_truth = truth
        raw_hypo = hypo

        for x in punctuation_all:
            truth = truth.replace(x, "")
            hypo = hypo.replace(x, "")

        truth = truth.replace("  ", " ")
        hypo = hypo.replace("  ", " ")

        if lang == "zh":
            truth = " ".join([x for x in truth])
            hypo = " ".join([x for x in hypo])
        elif lang == "en":
            truth = truth.lower()
            hypo = hypo.lower()
            
         
        wer = jiwer.wer(truth, hypo)
        cer = jiwer.cer(truth, hypo)
        
        
        all_refs.append(truth)
        all_hyps.append(hypo)
        wer_results.append(
            {
                "wav": Path(gen_wav).stem,
                "truth": raw_truth,
                "hypo": raw_hypo,
                "normalise_truth": truth,
                "normalise_hypo": hypo,
                "wer": wer,
                "cer": cer
            }
        )
   
    return wer_results,all_refs,all_hyps


def run_asr_indic_wer(args):
    rank, lang, test_set, ckpt_dir = args

    torch.cuda.set_device(rank)

    asr_model = load_conformer_model(lang, ckpt_dir=ckpt_dir)

    import unicodedata
    from zhon.hanzi import punctuation
    import jiwer

    punctuation_all = punctuation + string.punctuation

    wer_results = []
    all_refs = []
    all_hyps = []

    for gen_wav, prompt_wav, truth in tqdm(test_set):

        wav, sr = torchaudio.load(gen_wav)
        wav = torch.mean(wav, dim=0, keepdim=True).to("cuda")

        target_sample_rate = 16000

        if sr != target_sample_rate:
            resampler = torchaudio.transforms.Resample(
                orig_freq=sr,
                new_freq=target_sample_rate
            ).to("cuda")

            wav = resampler(wav)

        if wav.shape[-1] < 512:
            print(f"Skipping short audio: {gen_wav} | len={wav.shape[-1]}")
            continue

        transcription = asr_model(wav, lang, "ctc")

        raw_truth = truth
        raw_hypo = transcription

        # Unicode normalization
        truth = unicodedata.normalize("NFC", truth)
        transcription = unicodedata.normalize("NFC", transcription)

        hypo = transcription

        # Remove punctuation
        for x in punctuation_all:
            truth = truth.replace(x, "")
            hypo = hypo.replace(x, "")

        # Replace remaining Unicode punctuation
        truth = "".join(
            " " if unicodedata.category(c).startswith("P") else c
            for c in truth
        )

        hypo = "".join(
            " " if unicodedata.category(c).startswith("P") else c
            for c in transcription
        )

        # Normalize whitespace
        truth = " ".join(truth.split())
        hypo = " ".join(hypo.split())

        # Per-utterance WER
        wer = jiwer.wer(truth, hypo)
        cer =  jiwer.cer(truth, hypo)

        # Store normalized reference/hypothesis
        # for corpus-level WER/CER
        all_refs.append(truth)
        all_hyps.append(hypo)

        wer_results.append(
            {
                "wav": Path(gen_wav).stem,
                "raw_truth": raw_truth,
                "raw_hypo": raw_hypo,
                "normalise_truth": truth,
                "normalise_hypo": hypo,
                "wer": wer,
                "cer":cer,
            }
        )

    return wer_results, all_refs, all_hyps




# SIM Evaluation
def run_sim(args):
    rank, test_set, ckpt_dir = args
   
    device = f"cuda:{rank}"
 
    
    model = ECAPA_TDNN_SMALL(feat_dim=1024, feat_type="wavlm_large", config_path=None)
    state_dict = torch.load(ckpt_dir, weights_only=True, map_location=lambda storage, loc: storage)
    model.load_state_dict(state_dict["model"], strict=False)

    use_gpu = True if torch.cuda.is_available() else False
    if use_gpu: 
        model = model.cuda(device)
    model.eval()

    sim_results = []
    for gen_wav, prompt_wav, truth in tqdm(test_set):
        
        try:
            wav1, sr1 = torchaudio.load(gen_wav)
            wav2, sr2 = torchaudio.load(prompt_wav)

            if sr1 != 16000:
                wav1 = torchaudio.functional.resample(wav1, sr1, 16000)

            if sr2 != 16000:
                wav2 = torchaudio.functional.resample(wav2, sr2, 16000)
           
            if use_gpu:
                 
                wav1 = wav1.cuda(device)
                wav2 = wav2.cuda(device)
                
            if wav1.shape[-1] < 512:
                print(f"Skipping short gen wav: {gen_wav} | len={wav1.shape[-1]}")
                continue

            if wav2.shape[-1] < 512:
                print(f"Skipping short ref wav: {prompt_wav} | len={wav2.shape[-1]}")
                continue
            with torch.no_grad():
                emb1 = model(wav1)
                emb2 = model(wav2)

            sim = F.cosine_similarity(emb1, emb2)[0].item()
        
        # print(f"VSim score between two audios: {sim:.4f} (-1.0, 1.0).")
            sim_results.append(
                {
                    "wav": Path(gen_wav).stem,
                    "sim": sim,
                }
            )
        except Exception as e:
            print(f"Skipping bad pair:")
            print(f"  gen_wav    : {gen_wav}")
            print(f"  prompt_wav : {prompt_wav}")
            print(f"  Error      : {e}")
            continue


    return sim_results
