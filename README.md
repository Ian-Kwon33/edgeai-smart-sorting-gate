# Edge AI 스마트 분류 게이트 — 통합 코드 (Node A · B · C)

Pi 5 세 대가 UART 로 연결된 분류 게이트. A 가 카메라로 물체를 분류하고, B 가 게이트(서보)를 돌리고, C 가 IMU 제스처로 조작·기록한다.
통신 규칙은 `common/` 한 곳에 있고 **세 노드가 같은 파일을 쓴다**. 규칙 설명: `common/protocol.md`. 노드별 코드 설명: `docs/노드별_코드_설명.md`.

## 폴더

| 폴더 | 내용 |
|---|---|
| `common/` | `protocol.py`(메시지·파서·자체 점검), `uart_link.py`(수신 스레드·하트비트·ACK 재전송), `protocol.md`(문서) |
| `node_a/` | **Node A** `main.py`(메인), `infer.py`·`preprocess.py`·`camera.py`·`cam_utils.py`(카메라·추론), `capture.py`·`live_view.py` |
| `node_b/` | **Node B** `node_b_main.py`(FSM·통신·확장기능), `hw.py`(조이스틱·ADC·LED·서보 하드웨어) |
| `node_c/` | **Node C** `node_c_main.py`(HMI), `gesture_ml.py`(수집·학습·인식), `mlp_numpy.py`, `servo_cal.py`(서보 보정), `imu_sensor.py`, `config.py` |
| `tools/` | `test_integration.py`(세 노드 종단 시험), `test_gesture_pipeline.py`, `fake_node_b.py`, `uart_ping.py`(선 확인) 등 |
| `models/` | A 의 모델: `pre_node_a_int8.tflite`(시연·기본), `node_a_v2_int8.tflite`(직접 설계 CNN) |
| `data/` | `README.md`(촬영·분할 절차), `processed/`(전처리한 데이터셋) |
| `run_node_*.sh`, `node_*/setup.sh` | 노드별 실행·환경 설정 스크립트 |
| `logs/` | 실행하면 생기는 CSV 로그 (A: classify·tune, B: node_b, C: node_c) |
| `logs/오늘실험_20261210-11/` | 12/10~11 시험 기록 모음: A(30회 시험·모르는 물체·classify·tune), B(node_b), C(node_c·제스처 데이터·서보 보정). 파일 설명은 `목록.txt` |

각 보드에는 **저장소 전체**(또는 최소 `common/` + 자기 노드 폴더)를 같은 구조로 둔다. 코드는 `../common` 을 찾는다.

## 설치 (각 Pi 에서 한 번)

```bash
bash node_a/setup.sh      # B 는 node_b/setup.sh, C 는 node_c/setup.sh
```

모두 Python 이라 따로 빌드하지 않는다. `setup.sh` 는 가상환경(`~/ai_lab_env`)을 만들고 노드 폴더의 `requirements.txt` 를 설치한다.
`--system-site-packages` 는 apt 로 설치한 시스템 패키지(A 의 picamera2 등)를 가상환경에서도 쓰기 위한 옵션이다.

### config.txt 와 사용자 그룹

| 노드 | `/boot/firmware/config.txt` | 사용자 그룹 |
|---|---|---|
| A | `dtoverlay=uart4-pi5` | dialout, video |
| B | `dtoverlay=uart1-pi5`, `dtoverlay=uart2-pi5`, `dtoverlay=pwm-2chan`, `dtparam=spi=on` | dialout, gpio, spi |
| C | `dtparam=uart0=on`, `dtparam=i2c_arm=on` | dialout, i2c |

- 고친 뒤 재부팅한다. 그룹은 `sudo usermod -aG <그룹> $USER` 로 넣고 다시 로그인한다.
- C 는 로그인 콘솔이 UART0 를 잡지 않게 끈다: `sudo systemctl disable --now serial-getty@ttyAMA0`
- B 의 서보 신호는 GPIO12 다. PWM 이 나오지 않으면 `dtoverlay=pwm-2chan,pin=12,func=4,pin2=13,func2=4` 처럼 핀을 지정한다.

## 결선 (115200 8N1, TX–RX 교차, GND 공통)

| 링크 | 한쪽 | 다른 쪽 |
|---|---|---|
| L1: A ↔ B | A `/dev/ttyAMA4` (32번 TX, 33번 RX) | B `/dev/ttyAMA1` (27번 TX, 28번 RX) |
| L2: B ↔ C | B `/dev/ttyAMA2` (7번 TX, 29번 RX) | C `/dev/ttyAMA0` (8번 TX, 10번 RX) |

A 의 8번 핀(GPIO14) 출력이 손상되어 L1 을 위 핀으로 옮겼다. 코드의 기본 포트 값은 옮기기 전 값이라, 아래 실행 스크립트가 포트를 지정한다.

## 실행

```bash
./run_node_a.sh        # Pi A
./run_node_b.sh        # Pi B
./run_node_c.sh        # Pi C
```

- 압축을 푼 뒤 실행 권한이 없으면 `chmod +x run_node_*.sh` 를 먼저 한다.
- 옵션은 그대로 전달된다. 예: `./run_node_a.sh --fake-result can` (카메라 없이), `./run_node_c.sh --no-imu` (IMU 없이 메뉴만)
- 직접 설계 CNN 으로 실행: `./run_node_a.sh --model ../models/node_a_v2_int8.tflite`

선 확인 (다른 프로그램을 끄고 양쪽에서 동시에. 상대의 하트비트가 "받음:" 으로 보이면 된다):

```bash
python3 tools/uart_ping.py /dev/ttyAMA4     # A  (B 는 /dev/ttyAMA1)
python3 tools/uart_ping.py /dev/ttyAMA2     # B  (C 는 /dev/ttyAMA0)
```

## 컴퓨터 한 대에서 시험 (보드 없이)

```
python3 tools/test_integration.py        # A+B+C 가 TCP 로 연결되어 서로 패킷을 주고받는다 (센서·카메라·IMU 만 가짜)
python3 tools/test_gesture_pipeline.py   # 제스처 수집→학습→인식 '코드' 확인 (합성 신호, 정확도는 보고서에 쓰지 않는다)
python3 common/protocol.py               # 프로토콜 자체 점검 (쪼개진·붙은 패킷, 체크섬 오류, 비트 오류 10%)
python3 node_c/mlp_numpy.py              # NumPy MLP 의 역전파가 수치 미분과 맞는지
```
필요한 패키지: `pyserial numpy`.

## 팀이 합의한 동작

- **제스처 4종 (IMU-3)**: idle / circle / shake / tap. circle → B 가 IDLE→READY, shake → 확장2 원격 튜닝, tap → 직전 분류를 오분류로 표시(AI-6). 분류 요청(CHECK)은 조이스틱을 위로 민다.
- **GESTURE payload 는 2바이트** (gesture_id, prob%). 옛 1바이트도 B 가 받아 준다.
- **확장1** 조도 안정화(LED_BOOST 0x20): 저조도 → LED 단계 상승 → 회복 시간(≤500ms) 을 C 에 보고. **확장2** IMU 원격 튜닝(REMOTE_TUNE 0x21): τ(A)·조도 기준(B)·서보 오프셋(B), ACK ≤300ms. 자세한 규칙은 `common/protocol.md`.
- EVENT(0x07)의 `ref_seq` = B 가 보낸 REQ_CLASSIFY 의 SEQ = A 의 `classify_*.csv` 의 `req_seq` (C 의 tap 로그와 합쳐 혼동행렬).

## 보드 시험 기록

실제 보드에서 잰 결과의 원본은 `logs/오늘실험_20261210-11/` 에 있다(파일 설명은 `목록.txt`). 결과 정리와 남은 항목은 최종 보고서 6장·8장에 적었다.

## 알려진 한계

- B 에 노란 LED 가 없다(READY 초록, E-STOP·FAULT 빨강만). WAIT_RESULT 표시가 필요하면 GPIO 와 LED 를 하나 더 붙여 `hw.py` 의 `set_status_leds` 를 고친다.
- STATUS(0x06)의 `pot_adc` 자리에는 가변저항이 없어 조도 ADC 를 싣는다.
- 제스처는 동작이 시작되고 약 1초 뒤에 확정된다(1초 창 + 연속 5번 일치). 더 빠르게 하려면 `--need` 를 줄이되 오트리거가 늘 수 있다.
- `setup.sh` 와 `run_node_*.sh` 는 제출 직전에 정리한 것이라 보드에서 다시 실행해 확인하지 못했다.
