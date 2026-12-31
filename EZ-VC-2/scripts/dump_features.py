# accepts both segments and non-segments espnet datasets
# assumes data data is already in 16KHz
import os
import sys
import torch
import torch.multiprocessing as mp
import torchaudio
import argparse
import numpy as np
from tqdm import tqdm
import librosa
from cached_path import cached_path
from npy_append_array import NpyAppendArray

def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)

class XeusFeatureReader(object):
    def __init__(self, ckpt_path, device, layer=14):
        self.device = device
        from espnet2.tasks.ssl import SSLTask
        xeus_model, _ = SSLTask.build_model_from_file(os.path.join(ckpt_path, 'config.yaml'),os.path.join(ckpt_path, str(cached_path(f"hf://espnet/xeus/model/xeus_checkpoint_old.pth"))), device)
        self.model = xeus_model.eval()
        self.layer = layer

    def get_feats(self, x, sr=16000):
        with torch.no_grad():
            x_len = torch.LongTensor([len(x)]).to(self.device)
            # x = torch.Tensor([x.numpy()]).to(device)
            x = x.unsqueeze(0).to(self.device)
            # print(f"{x.shape=}")
            with torch.no_grad():
                outputs = self.model.encode(x, x_len, use_mask=False, use_final_output=False)
        return outputs[0][self.layer]
        
def extract_segments(start, end, wav_path):
    y, sr = librosa.load(path=wav_path, sr=16000, offset=start, duration=end-start)
    return y, sr

def infer(rank, all_args):
    args, chucked_data, problems, segmentExists = all_args
    device = f"cuda:{rank}"
    reader = XeusFeatureReader(args.model_path, device, args.layer)
    
        # NEW: one directory per GPU
    errors = []
    feature_path = os.path.join(args.outdir, f"kmeans_features_gpu{rank}.npy")
    with NpyAppendArray(feature_path) as feature_file:
        if segmentExists:
            for sid, wid, start, end, wav_path in tqdm(chucked_data[rank]):
                try:
                    wav_input_16khz, rate = extract_segments(float(start), float(end), wav_path)
                    wav_input_16khz = torch.Tensor(wav_input_16khz)
                    
                    feats=reader.get_feats(wav_input_16khz).squeeze()
                    feats = feats.detach().cpu().numpy()
                    feature_file.append(feats)

                except Exception as e:
                    print(sid, wid, start, end, wav_path, wav_input_16khz.shape, rate)
                    print(e)
                    errors.append(f"#- - - - - - - - - - - - - - - - - - - - - - - - - - -\nsegment id: {sid}\nwav id: {wid}\nstart: {start}\nend: {end}\nwav path: {wav_path}\nwav shape: {wav_input_16khz.shape}\nrate: {rate}\nException message: {e}\n")
        else:
            for utt, wav in tqdm(chucked_data[rank]):
                try:
                    wav_input_original, sampling_rate_original = torchaudio.load(wav)
                    if sampling_rate_original != 16000:
                        resampler = torchaudio.transforms.Resample(orig_freq=sampling_rate_original, new_freq=16000)
                        wav_input_16khz = resampler(wav_input_original).float()
                        print(f"Resampled from {sampling_rate_original} to 16000")
                    else:
                        wav_input_16khz = wav_input_original.float()

                    feats=reader.get_feats(wav_input_16khz).squeeze()
                    
                    # NEW: save features
                    feats = feats.detach().cpu().numpy()
                    feature_file.append(feats)
                
                except Exception as e:
                    print(utt, wav, wav_input_16khz.shape)
                    print(e)
                    errors.append(f"#- - - - - - - - - - - - - - - - - - - - - - - - - - -\nwav id: {utt}\nwav path: {wav}\nwav shape: {wav_input_16khz.shape}\nException message: {e}\n")
    
    problems[rank] = errors
  
    print(f"gpu{rank}: inference completed..")

def main(args):
    # for debugging puporses
    print("#- - - - - - - - - - - - - - - - - - - - - - - - - - -")
    print("Dataset: ")
    print(args.data_path)
    eprint(args.data_path)
    print("#- - - - - - - - - - - - - - - - - - - - - - - - - - -")

    segmentExists = False
    if os.path.isfile(os.path.join(args.data_path, "segments")):
        segmentExists = True
        with open(os.path.join(args.data_path, "segments"), "r") as f:
            segs = f.readlines()
        with open(os.path.join(args.data_path, "wav.scp"), "r") as f:
            wavs = f.readlines()
        utts = [s.strip().split()[0] for s in segs]
        wav_ids = [s.strip().split()[1] for s in segs]
        start = [s.strip().split()[2] for s in segs]
        end = [s.strip().split()[3] for s in segs]
        wavs = {w.strip().split(maxsplit=1)[0]: w.strip().split(maxsplit=1)[-1] for w in wavs}
        data = [(a, b, c, d, wavs[b]) for a, b, c, d in zip(utts, wav_ids, start, end)]
    else:
        with open(os.path.join(args.data_path, "wav.scp"), "r") as f:
            wavs = f.readlines()
        utts = [w.strip().split(maxsplit=1)[0] for w in wavs]
        wavs = [w.strip().split(maxsplit=1)[-1] for w in wavs]
        data = [(a, b) for a, b in zip(utts, wavs)]

    # spawn multiple processed for inference
    # chunk data into ngpu and split remaining data equally
    chunk_size = len(data) // args.ngpu
    chunked_data = [data[i * chunk_size:] if i==args.ngpu-1 else data[i * chunk_size: (i+1) * chunk_size] for i in range(args.ngpu)]
      # create output folder to save features
    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir)
        print("created output directory..")
    else:
        print("output directory already exists, skipping..")
    print("creates output directory..")
 
    errors = []
    with mp.Manager() as manager:
       
        problems = manager.dict()
        mp.spawn(infer, args=((args, chunked_data, problems, segmentExists),), nprocs=args.ngpu, join=True, start_method='spawn')
         
        for _, value in problems.items():
            errors += value

    final_file = os.path.join(args.outdir, "kmeans_features.npy")

    with NpyAppendArray(final_file) as out:
        for rank in range(args.ngpu):
            gpu_file = os.path.join(args.outdir, f"kmeans_features_gpu{rank}.npy")

            if os.path.exists(gpu_file):
                arr = np.load(gpu_file, mmap_mode="r")
                out.append(arr)
                os.remove(gpu_file)

    print(f"Final features saved to: {final_file}")
 
    with open(os.path.join(args.outdir, "errors"), "w") as f:
        f.writelines(errors)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True, help="Path to data folder")
    parser.add_argument("--model_class", choices=["xeus"], default="xeus", help="Model class (xeus only)")
    parser.add_argument("--model_path", required=True, help="path to model checkpoint")
    parser.add_argument("--layer", type=int, default=21, help="path to espnet data directory")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--ngpu", required=False, type=int, default=2, help="number of gpus/splits")
    args = parser.parse_args()
    main(args)
