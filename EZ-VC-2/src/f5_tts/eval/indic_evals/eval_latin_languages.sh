#!/usr/bin/env bash
set -euo pipefail

# Usage: bash eval_latin_languages.sh GENERATED_ROOT REFERENCE_WAV_ROOT
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/../../../.." && pwd)"
eval_root="${EVAL_DATASETS_ROOT:-${project_root}/../eval_datasets}"
gen_root="${1:?Provide the root directory of generated WAVs}"
wav_root="${2:?Provide the root directory of reference WAVs}"
gpu_nums="${GPU_NUMS:-1}"

for lang in fr nl de; do
    gen_dir="${gen_root}/${lang}"
    wav_dir="${wav_root}/${lang}/wavs"
    test_lst="${eval_root}/common-voices/${lang}/test_set.lst"
    for path in "$gen_dir" "$wav_dir" "$test_lst"; do
        if [[ ! -e "$path" ]]; then
            echo "Missing evaluation input: $path" >&2
            exit 1
        fi
    done

    echo "Evaluating ${lang}: WER, SIM, UTMOS"
    python "${script_dir}/eval_western_language.py" \
        -e wer -l "$lang" --gen_wav_dir "$gen_dir" \
        -p "$wav_dir" -m "$test_lst" --gpu_nums "$gpu_nums"
    python "${script_dir}/eval_western_language.py" \
        -e sim -l "$lang" --gen_wav_dir "$gen_dir" \
        -p "$wav_dir" -m "$test_lst" --gpu_nums "$gpu_nums"
    python "${script_dir}/eval_utmos.py" --audio_dir "$gen_dir"
done
