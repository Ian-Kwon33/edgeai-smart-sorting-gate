"""
preprocess.py — Node A 전처리 (학습할 때와 Pi에서 추론할 때 같은 함수를 쓴다)
==========================================================================
카메라 한 장(BGR, 480x640) → 가운데 정사각형 480x480 자르기 → IMG_SIZE x IMG_SIZE 로 줄이기
→ BGR 을 RGB 로 바꾸기 → uint8 배열 (IMG_SIZE, IMG_SIZE, 3)

  from preprocess import preprocess, load_image, to_float

  x = preprocess(frame)         # 카메라 프레임(BGR) 한 장 → 모델 입력용 uint8 RGB
  x = load_image("사진.jpg")     # 저장된 사진 한 장 → 같은 전처리
  f = to_float(x)               # 0~255 정수 → 0.0~1.0 실수 (float32)

왜 하나로 모았나
  학습 때와 추론 때 전처리가 조금이라도 다르면(자르는 위치, 줄이는 방법, 색 순서)
  정확도가 갑자기 떨어진다. 그래서 두 곳 모두 이 파일의 함수만 부른다.

가운데 정사각형만 쓰는 이유
  촬영 때 화면에 파란 정사각형(가운데 480x480)을 겹쳐 보여 주었고, 물건은 그 안에 놓았다.
  양옆 80픽셀씩은 판의 가장자리와 책상이 보여서 버린다.

주의 : 학습용 npz 는 반드시 Pi 에서 만든다.
  줄이기(cv2.resize)는 OpenCV 버전이 다르면 값이 아주 조금 달라질 수 있다.
  학습 데이터와 추론이 같은 컴퓨터(같은 OpenCV)에서 만들어져야 완전히 같다.
"""
import cv2
import numpy as np

IMG_SIZE = 96                                   # 모델 입력 한 변의 길이 (픽셀)
CLASS_NAMES = ["snack", "can", "box", "empty"]  # 모델 출력 번호 0, 1, 2, 3 의 이름
CLASS_IDS = [0, 1, 2, 0xFE]                     # UART RESULT 패킷에 실어 보내는 class_id
CLASS_KR = {"snack": "과자·라면 봉지류", "can": "캔", "box": "종이박스", "empty": "빈 검사대"}


def center_square(frame):
    """가로·세로 중 짧은 쪽에 맞춰 가운데 정사각형을 잘라 낸다 (640x480 → 480x480)"""
    h, w = frame.shape[:2]
    s = min(h, w)
    x0 = (w - s) // 2
    y0 = (h - s) // 2
    return frame[y0:y0 + s, x0:x0 + s]


def preprocess(frame_bgr, size=IMG_SIZE):
    """카메라 프레임(BGR uint8) 한 장 → 모델 입력 (size, size, 3) uint8, RGB 순서"""
    square = center_square(frame_bgr)
    small = cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA)  # 줄일 때는 INTER_AREA 가 깨끗하다
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def load_image(path, size=IMG_SIZE):
    """사진 파일 한 장을 읽어서 preprocess 를 적용한다 (실패하면 FileNotFoundError)"""
    frame = cv2.imread(path)                    # 카메라 프레임과 같은 BGR uint8
    if frame is None:
        raise FileNotFoundError(path)
    return preprocess(frame, size)


def to_float(x_uint8):
    """0~255 정수 배열 → 0.0~1.0 실수 배열 (float32). 학습·추론에서 같은 식을 쓴다"""
    return x_uint8.astype(np.float32) / 255.0


def class_index_to_id(index):
    """모델 출력 번호(0~3) → UART class_id (0, 1, 2, 0xFE)"""
    return CLASS_IDS[index]


if __name__ == "__main__":
    # 간단한 자체 점검 :  python3 preprocess.py 사진.jpg   (사진을 안 주면 합성 영상)
    import sys
    if len(sys.argv) > 1:
        frame = cv2.imread(sys.argv[1])
    else:
        frame = np.random.randint(0, 256, (480, 640, 3), np.uint8)
    x = preprocess(frame)
    f = to_float(x)
    print(f"입력 프레임 {frame.shape} {frame.dtype} → 전처리 {x.shape} {x.dtype} → 실수 {f.dtype} 범위 {f.min():.2f}~{f.max():.2f}")
    assert x.shape == (IMG_SIZE, IMG_SIZE, 3) and x.dtype == np.uint8
    assert center_square(frame).shape[:2] == (480, 480)
    print("OK")
