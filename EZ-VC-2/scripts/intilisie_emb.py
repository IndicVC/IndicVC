import os 
import torch 
from safetensors.torch import load_file, save_file
import random
from cached_path import cached_path

seed = 666
random.seed(seed)
os.environ["PYTHONHASHSEED"] = str(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


 
# PATHS

# F5-TTS base checkpoint and the vocabulary it was trained with.
ckpt_path = str(cached_path("hf://SWivid/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors"))
old_vocab_file = str(cached_path("hf://SWivid/F5-TTS/F5TTS_v1_Base/vocab.txt"))

 
# vocabulary are appended, and their checkpoint embeddings are initialized
# copying embeddings from existing tokens.
new_vocab_path = "path/yourvocab.txt"

# Output directories for the extended checkpoint and matching vocabulary.
# The script writes model_2700000.safetensors and vocab.txt inside them.
updated_ckpt_path = "EZ-VC-2/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units"
updated_vocab_save_path = "EZ-VC-2/data/Multilingual_TTS_Xeus_2000_units"


 

 
# EXPAND EMBEDDINGS (FIXED)
def expand_model_embeddings(ckpt_path, new_ckpt_path, num_new_tokens):

    ckpt = load_file(ckpt_path)
    ema_key = "ema_model.transformer.text_embed.text_embed.weight"
    ema_w = ckpt[ema_key]
    vocab_old, embed_dim = ema_w.shape
    vocab_new = vocab_old + num_new_tokens

    print(f"vocab_old={vocab_old}, embed_dim={embed_dim}")

    #  PAPER-STYLE INITIALIZATION
    def expand(w):
        new_w = torch.zeros((vocab_new, embed_dim))

        # keep old embeddings
        new_w[:vocab_old] = w

         
        # PAPER METHOD:
        # sample embeddings from existing tokens
         
        rand_idx = torch.randint(0, vocab_old, (num_new_tokens,))
        new_w[vocab_old:] = w[rand_idx].clone()

        return new_w

    ckpt[ema_key] = expand(ema_w)

    save_file(ckpt, new_ckpt_path)

    return vocab_new


 
# VOCAB EXTENSION
 
def vocab_extend(miss_symbols, updated_vocab_save_path, updated_ckpt_path):
    if not miss_symbols:
        return "No symbols to extend."

    os.makedirs(updated_ckpt_path, exist_ok=True)
    os.makedirs(os.path.dirname(updated_vocab_save_path), exist_ok=True)

    # load vocab
    with open(old_vocab_file, "r", encoding="utf-8-sig") as f:
        vocab = [l.rstrip("\n") for l in f]

    # ensure space token first
    if vocab[0] != " ":
        print("Warning: First vocab token is not space. Fixing it.")
        vocab.insert(0, " ")

    old_vocab_size = len(vocab)

    # append new symbols
    vocab.extend(miss_symbols)

    updated_vocab_save_path = os.path.join(updated_vocab_save_path, "vocab.txt")

    with open(updated_vocab_save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(vocab) + "\n")

    # expand model
    num_new_tokens = len(miss_symbols)
    new_ckpt_file = os.path.join(updated_ckpt_path, "model_2700000.safetensors")

    new_vocab_size = expand_model_embeddings(
        ckpt_path,
        new_ckpt_file,
        num_new_tokens=num_new_tokens
    )

    return (
        f"vocab old size : {old_vocab_size}\n"
        f"vocab new size : {new_vocab_size}\n"
        f"added          : {num_new_tokens}\n"
        f"symbols:\n" + "\n".join(miss_symbols)
    )


 
# VOCAB CHECK
 
def vocab_check(vocab_file, new_vocab_path):
    if not os.path.isfile(vocab_file):
        return f"{vocab_file} not found", []

    if not os.path.isfile(new_vocab_path):
        return f"{new_vocab_path} not found", []

    with open(vocab_file, "r", encoding="utf-8-sig") as f:
        old_vocab = set(l.strip("\n") for l in f if l.strip())

    with open(new_vocab_path, "r", encoding="utf-8-sig") as f:
        new_vocab = set(l.strip("\n") for l in f if l.strip())

    missing_symbols = [s for s in new_vocab if s not in old_vocab]

    if not missing_symbols:
        return "You can train using your language!", []

    info = f"{len(missing_symbols)} missing symbols found"
    return info, missing_symbols



# RUN
 
info, vocab_miss = vocab_check(old_vocab_file, new_vocab_path)
print(info)

if vocab_miss:
    result = vocab_extend(vocab_miss, updated_vocab_save_path, updated_ckpt_path)
    print(result)
 
