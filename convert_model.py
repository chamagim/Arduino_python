import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import tensorflow as tf

# 기존 h5 모델 경로
model_path = "keras_model.h5"
output_path = "keras_model_saved"

try:
    # 컴파일 없이 모델 로드 시도
    model = tf.keras.models.load_model(model_path, compile=False)
    print("✓ 모델 로드 성공")
    
    # SavedModel 형식으로 저장
    model.save(output_path)
    print(f"✓ 모델을 SavedModel 형식으로 저장: {output_path}")
    
except Exception as e:
    print(f"✗ 오류 발생: {e}")
    print("\n더 낮은 버전의 TensorFlow가 필요합니다.")
    print("다음 명령어를 실행하세요:")
    print("pip install tensorflow==2.13.0")
