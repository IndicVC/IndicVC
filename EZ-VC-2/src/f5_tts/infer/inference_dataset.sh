#!/usr/bin/env bash

 
project_root="Add root Path"
eval_root="${project_root}/../eval_datasets"

export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8

export CUDA_VISIBLE_DEVICES=4,5,6,7,8,9
 

#################################### Indic Languages ####################################


# mono_lingual_cross_speaker: includes both Rasa and IVR utterances and speakers.
# mono_lingual_cross_speaker_ivr_only: includes only IVR utterances and speakers.

# 500 Units

for lang in telugu tamil hindi punjabi bengali
do
    echo "========================================"
    echo "Running inference for: ${lang}"
    echo "========================================"
    python3 "${script_dir}/inference_meta_lst.py" \
      --config_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_500_units/F5TTS_v1_Base_units_500.yaml" \
      --ckpt_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_500_units/model_150000.pt" \
      --vocab_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_500_units/vocab.txt" \
      --test_wav_scp "${eval_root}/mono_lingual_cross_speaker/${lang}/test_set_wav.scp" \
      --test_data_file "${eval_root}/mono_lingual_cross_speaker/${lang}/test_set.lst" \
      --km_path "${project_root}/kmeans/kmeans_500.pkl" \
      --output_dir  path_outputs/500/mono_lingual_cross_speaker/${lang}/
    echo "Completed: ${lang}"
done


# 2000 units
for lang in telugu tamil hindi punjabi bengali
do
    echo "========================================"
    echo "Running inference for: ${lang}"
    echo "========================================"
    python3 "${script_dir}/inference_meta_lst.py" \
      --config_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/F5TTS_v1_Base_units_2k.yaml" \
      --ckpt_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/model_150000.pt" \
      --vocab_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/vocab.txt" \
      --test_wav_scp "${eval_root}/mono_lingual_cross_speaker/${lang}/test_set_wav.scp" \
      --test_data_file "${eval_root}/mono_lingual_cross_speaker/${lang}/test_set.lst" \
      --km_path "${project_root}/kmeans/kmeans_2000.pkl" \
      --output_dir  path_outputs/2000/mono_lingual_cross_speaker/${lang}/
    echo "Completed: ${lang}"
done



#################################### kathbath ####################################


# 2000 units
for lang in telugu tamil hindi punjabi bengali
do
    echo "========================================"
    echo "Running inference for: ${lang}"
    echo "========================================"
    python3 "${script_dir}/inference_meta_lst.py" \
      --config_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/F5TTS_v1_Base_units_2k.yaml" \
      --ckpt_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/model_150000.pt" \
      --vocab_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/vocab.txt" \
      --test_wav_scp "${eval_root}/kathbath/${lang}/test_set_wav.scp"\
      --test_data_file "${eval_root}/kathbath/${lang}/test_set.lst"\
      --km_path "${project_root}/kmeans/kmeans_2000.pkl" \
      --output_dir  path_outputs/2000/kathbath/${lang}/
    echo "Completed: ${lang}"
done




#################################### Common Voices ####################################

# Download the Common Voice test sets from the Google Drive link in the README before running.
# Languages: German (de), French (fr), and Dutch (nl).
 
 

for lang in fr de nl; do

  echo "========================================"
  echo "Running inference for: ${lang}"
  echo "========================================"

  python3 "${script_dir}/inference_meta_lst.py" \
    --config_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/F5TTS_v1_Base_units_2k.yaml" \
    --ckpt_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/model_150000.pt" \
    --vocab_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/vocab.txt" \
    --test_wav_scp "${eval_root}/common-voices/${lang}/test_set_wav.scp" \
    --test_data_file "${eval_root}/common-voices/${lang}/test_set.lst" \
    --km_path "${project_root}/kmeans/kmeans_2000.pkl" \
    --output_dir path_outputs/2000/unseen/${lang}/ \
    || exit 1

  echo "Completed inference for: ${lang}"

done

echo "All languages completed successfully."
 
 


#################################### Cross-Lingual (Indic to English) ####################################
# Cross-lingual test set: get the utterance IDs and audio path information
# from the cross_lingual/ folder in this repository, then set the local
# --test_wav_scp and --test_data_file paths below:
# https://github.com/Cross-Lingual-TTS-for-Indian-Languages/Cross-Lingual-TTS-Indic-Test-Set/


python3 "${script_dir}/inference_meta_lst.py" \
  --config_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/F5TTS_v1_Base_units_2k.yaml" \
  --ckpt_file  "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/model_150000.pt" \
  --vocab_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/vocab.txt" \
  --test_wav_scp "${eval_root}/cross_lingual/test_set_wav.scp" \
  --test_data_file "${eval_root}/cross_lingual/gen_english.lst" \
  --km_path "${project_root}/kmeans/kmeans_2000.pkl" \
  --output_dir path_outputs/2000/crosslingual/



#################################### LibriSpeech #########################################

 
python3 "${script_dir}/inference_meta_lst.py" \
  --config_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/F5TTS_v1_Base_units_2k.yaml" \
  --ckpt_file  "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/model_150000.pt" \
  --vocab_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/vocab.txt" \
  --test_wav_scp  "${eval_root}/LibriSpeech/espnet/vc_cross_speaker/test_set_wav.scp" \
  --test_data_file  "${eval_root}/LibriSpeech/espnet/vc_cross_speaker/test_set.lst"  \
  --km_path 
  

python3 "${script_dir}/infer_cli_seed_tts.py" \
 --config_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/F5TTS_v1_Base_units_2k.yaml" \
  --ckpt_file  "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/model_150000.pt" \
  --vocab_file "${project_root}/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/vocab.txt" \
  --test_data_file "${eval_root}/seedtts_testset/en/non_para_reconstruct_meta.lst" \
  --km_path "${project_root}/kmeans/kmeans_2000.pkl" \
  --output_dir path_outputs/2000//seed-tts/

 
