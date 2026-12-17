# Node A (Vision/AI) 코드 — Edge AI 스마트 분류 게이트

> 통합 README(A·B·C 전체, 실행·시험·합의 사항)는 `README.md` 를 본다. 이 파일은 Node A 만의 설명이다.

카메라로 물체를 보고 → 공개 모델(MobileNetV2) 기반 INT8 모델로 분류하고 → UART 로 Node B 에 결과를 보낸다.

## 폴더

| 폴더 | 내용 |
|---|---|
| `common/` | **노드 간 UART 프로토콜.** `protocol.py`(코드, 자체 점검 포함), `uart_link.py`(UART 송수신·하트비트·ACK 재전송), `protocol.md`(설명·예제 바이트). 모든 노드가 같은 규칙을 쓴다 |
| `node_a/` | Node A 프로그램. `main.py`(메인), `infer.py`(LiteRT 추론), `preprocess.py`(전처리), `camera.py`·`cam_utils.py`·`capture.py`·`live_view.py`(카메라, 촬영) |
| `tools/` | `fake_node_b.py`(가짜 B), `uart_ping.py`(선 확인), `make_dataset.py`(데이터 분할), `train_cnn.py`·`train_pretrained.py`(학습, PC 에서) |
| `models/` | Pi 에서 쓰는 모델. **`pre_node_a_int8.tflite`(최종, 636KB)**, 비교용 `node_a_int8.tflite` 등 |

## Node A 실행 (Pi, 가상환경 `ai_lab_env` 켠 상태, `node_a/` 에서)

```bash
python3 main.py --fake-result can      # 가짜 A: 카메라·모델 없이 항상 can(1)로 답한다 (B 와 통신만 시험할 때)
python3 main.py --port /dev/ttyAMA4                        # 진짜: 카메라 + INT8 모델로 분류해서 RESULT 를 보낸다
python3 main.py --port /dev/ttyAMA4 --verbose              # 주고받는 패킷을 모두 출력
```

필요한 패키지(Pi): `ai-edge-litert`, `pyserial`, `opencv`, `numpy`, `picamera2`.

## UART (L1: A ↔ B)

- A: `/dev/ttyAMA4` (물리 핀 32 TX, 33 RX, `dtoverlay=uart4-pi5`), B: `/dev/ttyAMA1` (물리 핀 27 TX, 28 RX, `dtoverlay=uart1-pi5`). A 의 8번 핀이 손상되어 옮겼다. 실행할 때 `--port /dev/ttyAMA4` 를 붙인다(저장소 최상위의 `run_node_a.sh` 가 붙여 준다).
- 115200 bps, 8N1, **TX–RX 교차, GND 공통**, 3.3V
- 프레임: `AA 55 | LEN | TYPE | SEQ | PAYLOAD | CHKSUM` (LEN = TYPE 부터 PAYLOAD 끝까지, CHKSUM = LEN 부터 PAYLOAD 끝까지 합 & 0xFF, Big-endian)
- 예제: RESULT(class 1, conf 92, 8ms, SEQ 5) = `AA 55 06 02 05 01 5C 00 08 72`
- 자세한 메시지 표와 규칙: `common/protocol.md`

## 선이 이어졌는지 확인

양쪽에서 (다른 프로그램은 끄고) 실행하면 서로 하트비트가 "받음:" 으로 보여야 한다.

```bash
python3 tools/uart_ping.py /dev/ttyAMA4     # A (B 는 /dev/ttyAMA1)
```

## 한 대로 시험 (B 없이)

```bash
python3 tools/fake_node_b.py --tcp 5555 --count 10          # 터미널 1: 가짜 B
python3 node_a/main.py --fake-result can --port socket://127.0.0.1:5555 --max 10    # 터미널 2: A
python3 tools/fake_node_b.py --tcp 5556 --count 12 --corrupt 40 --ack-drop 40   # 오류 주입 시험
```

## 클래스

| 모델 출력 | UART class_id | 의미 |
|---|---|---|
| 0 | 0 | snack (과자·라면 봉지, 파우치) |
| 1 | 1 | can (캔) |
| 2 | 2 | box (종이박스) |
| 3 | 0xFE | EMPTY (빈 검사대) |
| — | 0xFF | UNKNOWN (신뢰도 < τ, τ 는 임시 70%) |

## 모델

MobileNetV2(α=0.35, ImageNet 사전학습 가중치)를 우리가 찍은 사진 504장으로 미세조정한 모델이다 (공개 사진은 쓰지 않고 가중치만 사용).
test(다른 촬영자) 정확도 97.8%, Pi 5 에서 추론 약 0.3ms. 사진과 학습 결과 정리는 별도 문서에 있다.
