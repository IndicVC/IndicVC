#!/usr/bin/env bash
set -euo pipefail

# Usage: bash eval_indic_languages.sh {mono|ivr|kathbath|cross} GENERATED_ROOT
# GENERATED_ROOT contains one subdirectory per language (or cross-language direction).
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/../../../.." && pwd)"
eval_root="${EVAL_DATASETS_ROOT:-${project_root}/../eval_datasets}"
mode="${1:?Choose mono, ivr, kathbath, or cross}"
gen_root="${2:?Provide the root directory of generated WAVs}"
gpu_nums="${GPU_NUMS:-1}"

case "$mode" in
    mono) test_root="${eval_root}/mono_lingual_cross_speaker" ;;
    ivr) test_root="${eval_root}/mono_lingual_cross_speaker_ivr_only" ;;
    kathbath) test_root="${eval_root}/kathbath" ;;
    cross) test_root="${eval_root}/indic_to_indic" ;;
    *) echo "Unknown evaluation set: $mode" >&2; exit 2 ;;
esac

if [[ "$mode" == cross ]]; then
    entries=("telugu_to_hindi:hi" "tamil_to_bengali:bn" "bengali_to_punjabi:pa")
else
    entries=("telugu:te" "tamil:ta" "hindi:hi" "punjabi:pa" "bengali:bn")
fi

for entry in "${entries[@]}"; do
    name="${entry%%:*}"
    lang_id="${entry##*:}"
    gen_dir="${gen_root}/${name}"
    wav_scp="${test_root}/${name}/test_set_wav.scp"
    test_lst="${test_root}/${name}/test_set.lst"
    for path in "$gen_dir" "$wav_scp" "$test_lst"; do
        if [[ ! -e "$path" ]]; then
            echo "Missing evaluation input: $path" >&2
            exit 1
        fi
    done

    echo "Evaluating ${name}: WER, SIM, UTMOS"
    python "${script_dir}/eval_indic_language.py" \
        -e wer -l "$lang_id" --gen_wav_dir "$gen_dir" \
        -p "$wav_scp" -m "$test_lst" --gpu_nums "$gpu_nums"
    python "${script_dir}/eval_indic_language.py" \
        -e sim -l "$lang_id" --gen_wav_dir "$gen_dir" \
        -p "$wav_scp" -m "$test_lst" --gpu_nums "$gpu_nums"
    python "${script_dir}/eval_utmos.py" --audio_dir "$gen_dir"
done
