#!/usr/bin/env bash
set -euo pipefail

# Usage: bash english.sh {librispeech|libritts|seedtts} GENERATED_DIR REFERENCE_ROOT METADATA_LIST
# For Seed-TTS, REFERENCE_ROOT is unused; pass "-".
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mode="${1:?Choose librispeech, libritts, or seedtts}"
gen_dir="${2:?Provide generated WAV directory}"
reference_root="${3:?Provide reference WAV root (or - for Seed-TTS)}"
test_lst="${4:?Provide evaluation metadata list}"
gpu_nums="${GPU_NUMS:-1}"

for path in "$gen_dir" "$test_lst"; do
    if [[ ! -e "$path" ]]; then
        echo "Missing evaluation input: $path" >&2
        exit 1
    fi
done

case "$mode" in
    librispeech) eval_script="${script_dir}/eval_librispeech_test_clean.py"; path_arg="-p" ;;
    libritts) eval_script="${script_dir}/eval_english.py"; path_arg="-p" ;;
    seedtts) eval_script="${script_dir}/eval_seedtts_testset.py"; path_arg="" ;;
    *) echo "Unknown evaluation set: $mode" >&2; exit 2 ;;
esac

if [[ -n "$path_arg" && ! -e "$reference_root" ]]; then
    echo "Missing reference audio input: $reference_root" >&2
    exit 1
fi

for metric in wer sim; do
    cmd=(python "$eval_script" -e "$metric" -l en --gen_wav_dir "$gen_dir" -m "$test_lst" --gpu_nums "$gpu_nums")
    if [[ -n "$path_arg" ]]; then
        cmd+=("$path_arg" "$reference_root")
    fi
    "${cmd[@]}"
done
python "${script_dir}/eval_utmos.py" --audio_dir "$gen_dir"
