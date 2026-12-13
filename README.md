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
| `models/` | A 의 모델 `pre_node_a_int8.tflite`(최종) |
| `logs/` | 실행하면 생기는 CSV 로그 (A: classify·tune, B: node_b, C: node_c) |
| `logs/오늘실험_20261210-11/` | 12/10~11 시험 기록 모음: A(30회 시험·모르는 물체·classify·tune), B(node_b), C(node_c·제스처 데이터·서보 보정). 파일 설명은 `목록.txt` |

각 보드에는 **저장소 전체**(또는 최소 `common/` + 자기 노드 폴더)를 같은 구조로 둔다. 코드는 `../common` 을 찾는다.

## 실행

```
Node A (Pi, 가상환경 켠 상태):  cd node_a && python3 main.py            # 진짜(카메라+모델)
                                          python3 main.py --fake-result can   # 카메라 없이 항상 can 으로 답함
Node B (Pi):                    cd node_b && python3 node_b_main.py
Node C (Pi):                    cd node_c && python3 node_c_main.py         # IMU + 제스처 모델
                                          python3 node_c_main.py --no-imu    # IMU 없이 메뉴로만
```

패키지: A `ai-edge-litert pyserial opencv numpy picamera2`, B `pyserial spidev gpiozero rpi-hardware-pwm`, C `pyserial numpy smbus2` (`requirements.txt` 참고).
UART 를 쓰려면 각 Pi 에서 `dtparam=uart0=on`(B 는 `dtoverlay=uart2-pi5` 도) 을 켜고 `sudo systemctl disable --now serial-getty@ttyAMA0` 후 재부팅한다.
선이 이어졌는지 확인: 양쪽에서 `python3 tools/uart_ping.py /dev/ttyAMA0` (서로 하트비트가 "받음:" 으로 보여야 한다).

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

## 보드에서 직접 확인해야 하는 것 (컴퓨터 시험으로는 증명되지 않음)

| 노드 | 확인할 것 |
|---|---|
| 공통 | A↔B, B↔C 선: 하트비트가 양쪽 터미널에 보이는가 (`[UART A] 하트비트 수신 시작`) |
| B | 서보 ±40°, 조이스틱 방향, E-STOP ≤100ms, **확장1 회복 시간을 실제 CdS 센서로 10회** (컴퓨터 시험의 센서는 모델이라 시간이 다르다) |
| C | **팀원 3명이 `gesture_ml.py collect` 로 클래스당 40개 이상**, 학습 후 정확도 ≥ 90%, 5분 idle 오트리거 ≤ 1회, 서보 보정(메뉴 2) RMSE ≤ 3° |
| A | 카메라 고정 후 초점 재조정, 실시간 30회 시험, τ 를 오분류·UNKNOWN 그래프로 결정(AI-5) |

## 알려진 한계

- B 에 노란 LED 가 없다(READY 초록, E-STOP·FAULT 빨강만). WAIT_RESULT 표시가 필요하면 GPIO 와 LED 를 하나 더 붙여 `hw.py` 의 `set_status_leds` 를 고친다.
- STATUS(0x06)의 `pot_adc` 자리에는 가변저항이 없어 조도 ADC 를 싣는다.
- 제스처는 동작이 시작되고 약 1초 뒤에 확정된다(1초 창 + 연속 5번 일치). 더 빠르게 하려면 `--need` 를 줄이되 오트리거가 늘 수 있다.
