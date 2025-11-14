import tensorflow.keras
import numpy as np
import cv2
import time
import serial
import serial.tools.list_ports

my_serial = None

class DummySerial:
    """Arduino가 없을 때 사용하는 더미 시리얼 포트"""
    def __init__(self):
        self.is_open = True
    
    def write(self, data):
        print(f"[시뮬레이션] Arduino로 전송: {data.decode().strip()}")
    
    def close(self):
        self.is_open = False
        print("더미 시리얼 포트 종료")

def send_servo(digree):
        global my_serial
        if my_serial and my_serial.is_open:
                sendData = f"SERVO{digree}\n"
                my_serial.write( sendData.encode() )
        else:
                print("경고: 시리얼 포트가 연결되지 않았습니다.")
        
def main():
        camera = cv2.VideoCapture(0)
        camera.set(3,640)
        camera.set(4,480)
        
        model_path = r"keras_model.h5"
        model = tensorflow.keras.models.load_model(model_path)
        labels_path = r"labels.txt"
        
        while( camera.isOpened() ):
                _, image = camera.read()
                
                size = (224, 224)
                image_resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                
                image_normalized = (image_resized.astype(np.float32) / 127.0) - 1
                
                image_normalized = image_normalized.reshape((1, 224, 224, 3))
                
                # 예측 및 신뢰도(확률) 처리
                prediction = model.predict(image_normalized)
                confidences = prediction[0]
                result = int(np.argmax(confidences))

                # 라벨 파일 읽기: 각 라인 끝 공백 제거
                with open(labels_path, 'r', encoding='UTF8') as f :
                    readLines = [l.strip() for l in f.readlines()]

                label = readLines[result] if result < len(readLines) else f"index_{result}"
                confidence = float(confidences[result])
                print(f"{result} {label} ({confidence:.3f})")

                # 이미지에 라벨과 신뢰도 오버레이
                cv2.putText(image, f"{label} {confidence:.2f}", (10,30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)

                if "기린" in label:
                    print("문열림")
                    send_servo(180)
                    time.sleep(1.0)
                else:
                    send_servo(0)
                    
                if cv2.waitKey(100) == ord('q'):
                    break 
        
        cv2.destroyAllWindows()
        
if __name__ == '__main__':
    ports = list(serial.tools.list_ports.comports())
    print(f"사용 가능한 포트: {ports}")

    arduino_found = False
    for p in ports:
        if 'Arduino Uno' in p.description:
            print(f"{p} 포트에 연결하였습니다.")
            my_serial = serial.Serial(p.device, baudrate=9600, timeout=1.0)
            time.sleep(2.0)
            arduino_found = True
            break

    if not arduino_found:
        print("Arduino Uno를 찾을 수 없습니다. 더미 시리얼 포트로 시뮬레이션합니다.")
        my_serial = DummySerial()

    main()

    if my_serial and my_serial.is_open:
        my_serial.close()
            