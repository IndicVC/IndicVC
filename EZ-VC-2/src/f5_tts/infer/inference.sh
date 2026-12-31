 
#Inference

CUDA_VISIBLE_DEVICES=0 python inference_single_pair.py \
  EZ-VC-2/src/f5_tts/infer/examples/english/male_1.wav \
 yeah  EZ-VC-2/src/f5_tts/infer/examples/english/female_2.wav \
  converted.wav \
  --config_file EZ-VC-2/src/f5_tts/configs/F5TTS_v1_Base_units_2k.yaml \
  --ckpt_file EZ-VC-2/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/model_150000.pt \
  --vocab_file EZ-VC-2/ckpts/F5TTS_v1_Base_vocos_custom_Multilingual_TTS_Xeus_2000_units/vocab.txt \
  --km_path EZ-VC-2/kmeans/kmeans_2000.pkl \
  --xeus_config_file EZ-VC-2/src/f5_tts/infer/xeus/config.yaml \
  --xeus_ckpt_file "str(cached_path(f"hf://espnet/xeus/model/xeus_checkpoint_old.pth"))" \
  --token_map_file EZ-VC-2/kmeans/unicode_token_mapping.txt
  