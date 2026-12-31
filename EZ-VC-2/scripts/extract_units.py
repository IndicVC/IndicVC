# accepts both segments and non-segments espnet datasets
# assumes data data is already in 16KHz
import os
import sys
import shutil
import torch
import torch.multiprocessing as mp
import torchaudio
import joblib
import argparse
import numpy as np
from tqdm import tqdm
import librosa

def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)

class XeusFeatureReader(object):
    def __init__(self, ckpt_path, device, layer=14):
        self.device = device
        from espnet2.tasks.ssl import SSLTask
        xeus_model, _ = SSLTask.build_model_from_file(os.path.join(ckpt_path, 'config.yaml'),os.path.join(ckpt_path, 'xeus_checkpoint_old.pth'), device)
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
        
class ApplyKmeans(object):
    def __init__(self, km_path, device):
        self.km_model = joblib.load(km_path)
        self.C_np = self.km_model.cluster_centers_.transpose()
        self.Cnorm_np = (self.C_np ** 2).sum(0, keepdims=True)

        self.C = torch.from_numpy(self.C_np).to(device)
        self.Cnorm = torch.from_numpy(self.Cnorm_np).to(device)

        self.C = self.C
        self.Cnorm = self.Cnorm

    def __call__(self, x):
        if isinstance(x, torch.Tensor):
            dist = (
                x.pow(2).sum(1, keepdim=True)
                - 2 * torch.matmul(x, self.C)
                + self.Cnorm
            )
            return dist.argmin(dim=1).cpu().numpy()
        else:
            dist = (
                (x ** 2).sum(1, keepdims=True)
                - 2 * np.matmul(x, self.C_np)
                + self.Cnorm_np
            )
            return np.argmin(dist, axis=1)

def extract_segments(start, end, wav_path):
    y, sr = librosa.load(path=wav_path, sr=16000, offset=start, duration=end-start)
    return y, sr

def infer(rank, all_args):
    args, chucked_data, results, problems, segmentExists = all_args
    device = f"cuda:{rank}"
    reader = XeusFeatureReader(args.model_path, device, args.layer)
    km_model = ApplyKmeans(args.kmeans_model, device)
    uc_units = []
    errors = []
    if segmentExists:
        for sid, wid, start, end, wav_path in tqdm(chucked_data[rank]):
            try:
                wav_input_16khz, rate = extract_segments(float(start), float(end), wav_path)
                wav_input_16khz = torch.Tensor(wav_input_16khz)
                
                # extract units from the selected Xeus layer
                uc_units.append((sid, km_model(reader.get_feats(wav_input_16khz).squeeze())))
            except Exception as e:
                print(sid, wid, start, end, wav_path, wav_input_16khz.shape, rate)
                print(e)
                errors.append(f"#- - - - - - - - - - - - - - - - - - - - - - - - - - -\nsegment id: {sid}\nwav id: {wid}\nstart: {start}\nend: {end}\nwav path: {wav_path}\nwav shape: {wav_input_16khz.shape}\nrate: {rate}\nException message: {e}\n")
    else:
        for utt, wav in tqdm(chucked_data[rank]):
            try:
                # wav_input_16khz = torchaudio.load(wav)[0]
                wav_input_original, sampling_rate_original = torchaudio.load(wav)
                if sampling_rate_original != 16000:
                    resampler = torchaudio.transforms.Resample(orig_freq=sampling_rate_original, new_freq=16000)
                    wav_input_16khz = resampler(wav_input_original).float()
                    print(f"Resampled from {sampling_rate_original} to 16000")
                else:
                    wav_input_16khz = wav_input_original.float()

                # extract units from the selected Xeus layer
                uc_units.append((utt, km_model(reader.get_feats(wav_input_16khz.squeeze(0)).squeeze())))
            except Exception as e:
                print(utt, wav, wav_input_16khz.shape)
                print(e)
                errors.append(f"#- - - - - - - - - - - - - - - - - - - - - - - - - - -\nwav id: {utt}\nwav path: {wav}\nwav shape: {wav_input_16khz.shape}\nException message: {e}\n")
    results[rank] = uc_units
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

    uc_units = []
    errors = []
    with mp.Manager() as manager:
        results = manager.dict()
        problems = manager.dict()
        mp.spawn(infer, args=((args, chunked_data, results, problems, segmentExists),), nprocs=args.ngpu, join=True, start_method='spawn')
        for _, value in results.items():
            uc_units += value
        for _, value in problems.items():
            errors += value

    # sort list according to utterance ids (not required, sequentially processing inside wach process)
    uc_units = sorted(uc_units, key=lambda x: x[0])    
    
    res_uc, res_c, res_d = [], [], []
    for utt, uc_unit in tqdm(uc_units):
        c_unit, dur = torch.unique_consecutive(torch.from_numpy(uc_unit), return_counts=True)
        res_uc.append(utt + " " + " ".join(list(map(str, uc_unit.tolist()))) + "\n")
        res_c.append(utt + " " + " ".join(list(map(str, c_unit.tolist()))) + "\n")
        res_d.append(utt + " " + " ".join(list(map(str, dur.tolist()))) + "\n")

    # create output folder to save features
    if os.path.exists(args.outdir):
        shutil.rmtree(args.outdir)
        print("removed existing directory..")
    os.makedirs(args.outdir, exist_ok=True)
    print("creates output directory..")

    with open(os.path.join(args.outdir, "units_uc"), "w") as f:
        f.writelines(res_uc)
    with open(os.path.join(args.outdir, "units_c"), "w") as f:
        f.writelines(res_c)
    with open(os.path.join(args.outdir, "units_d"), "w") as f:
        f.writelines(res_d)
    with open(os.path.join(args.outdir, "errors"), "w") as f:
        f.writelines(errors)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True, help="Path to data folder")
    parser.add_argument("--model_class", choices=["xeus"], default="xeus", help="Model class (xeus only)")
    parser.add_argument("--model_path", required=True, help="path to model checkpoint")
    parser.add_argument("--kmeans_model", required=True, help="Path to kmeans model")
    parser.add_argument("--layer", type=int, default=14, help="Xeus encoder layer")
    parser.add_argument("--outdir", required=True, help="Output directory")
    parser.add_argument("--ngpu", required=False, type=int, default=2, help="number of gpus/splits")
    args = parser.parse_args()
    main(args)
