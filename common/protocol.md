# 노드 간 UART 프로토콜 (COM-1~5)

코드: `common/protocol.py` (메시지 정의·만들기·풀기·파서, 자체 점검) 와 `common/uart_link.py` (수신 스레드·하트비트·ACK 재전송).
A, B, C 세 노드가 **같은 두 파일**을 쓴다. 다른 언어(C/C++)로 구현할 노드는 이 문서와 아래 예제 바이트로 맞춘다.
메시지를 바꾸면 **protocol.py 와 이 문서를 함께** 고친다. `python3 common/protocol.py` 로 자체 점검을 돌린다.

## 링크

| 링크 | Node B 쪽 | 상대 쪽 | 설정 |
|---|---|---|---|
| L1: A ↔ B | B `/dev/ttyAMA1` (물리 핀 27 TX·28 RX) | Node A `/dev/ttyAMA4` (물리 핀 32 TX·33 RX) | A: `dtoverlay=uart4-pi5`, B: `dtoverlay=uart1-pi5` |
| L2: B ↔ C | B `/dev/ttyAMA2` (GPIO4 TX, GPIO5 RX, 물리 핀 7·29) | Node C `/dev/ttyAMA0` (물리 핀 8·10) | B: `dtoverlay=uart2-pi5`, C: `dtparam=uart0=on`, `serial-getty@ttyAMA0` 끄기 |

115200 bps, 8N1, **TX–RX 교차**, **GND 공통**, 3.3V 신호. 5V 핀끼리 연결 금지.
(옛 C 코드는 C 쪽 포트가 `/dev/ttyAMA2` 로 되어 있었다. C 보드에서는 `/dev/ttyAMA0` 이 맞다.)

## 프레임

```
0xAA | 0x55 | LEN | TYPE | SEQ | PAYLOAD (0~n 바이트) | CHKSUM
```

- `LEN`: TYPE 부터 PAYLOAD 끝까지의 바이트 수 = 2 + (PAYLOAD 길이)
- `SEQ`: 0~255 순환. 보내는 쪽이 메시지(하트비트·ACK 포함)마다 1씩 올린다
- `CHKSUM`: LEN 부터 PAYLOAD 끝까지 모든 바이트의 합 & 0xFF
- PAYLOAD 의 2바이트 이상 숫자는 **Big-endian**

**예제 (그대로 구현해서 같은 바이트가 나오면 맞다)**

| 메시지 | 바이트 |
|---|---|
| RESULT (class_id=1, conf=92, infer_ms=8), SEQ=5 | `AA 55 06 02 05 01 5C 00 08 72` |
| REMOTE_TUNE (target=3, delta=+1), SEQ=9 | `AA 55 04 21 09 03 01 32` |

## 메시지 표

| TYPE | 이름 | 방향 | PAYLOAD | ACK |
|---|---|---|---|---|
| 0x01 | REQ_CLASSIFY | B → A | trigger(u8: 0=조이스틱 CHECK, 1=자동·확장), light_adc(u16) | — |
| 0x02 | RESULT | A → B | class_id(u8), conf(u8, 0~100), infer_ms(u16) | **예** |
| 0x03 | GESTURE | C → B | gesture_id(u8), prob(u8, %) — **2바이트** | 예 |
| 0x04 | CAL_SET | C → B | pulse_us(u16) | 예 |
| 0x05 | CAL_COEF | C → B | slope(i32), intercept(i32) (×1000) | 예 |
| 0x06 | STATUS | B → A, C | state(u8), angle(i8), pot_adc(u16) (pot_adc 자리에 조도 ADC) | — |
| 0x07 | EVENT | B → C | ref_seq(u8), class_id(u8), conf(u8), latency_ms(u16) | — |
| 0x0E | HEARTBEAT | 양방향 | uptime_s(u16) | — |
| 0x0F / 0x10 | ACK / NACK | 양방향 | 대상 SEQ(u8) | — |
| 0x20 | LED_BOOST | B → C | mode(u8), duty_pct(u8), light_adc(u16), recover_ms(u16) | 예 |
| 0x21 | REMOTE_TUNE | C → B (target 3 은 B → A 로 중계) | target(u8), delta(i8) | 예 |
| 0x22 | SERVO_TEST | C → B | angle(i16) — 범위(±40°) 밖 지령 시험, 보정 검증용 | 예 |

### class_id (RESULT, EVENT)

| class_id | 의미 | 모델 출력 번호 |
|---|---|---|
| 0 | snack (과자·라면 봉지, 파우치) | 0 |
| 1 | can (캔) | 1 |
| 2 | box (종이박스) — 원래 플라스틱병이었으나 변경 | 2 |
| 0xFE | EMPTY (빈 검사대) | 3 |
| 0xFF | UNKNOWN (신뢰도 < τ) | — |

### gesture_id (GESTURE) — IMU-3 의 4종

| gesture_id | 이름 | 동작 |
|---|---|---|
| 0 | idle | 보내지 않는다 |
| 1 | circle | C 가 GESTURE(1) 을 B 에 보낸다 → B 가 IDLE → READY |
| 2 | shake | C 가 GESTURE 가 아니라 **REMOTE_TUNE** 을 보낸다 (확장2) |
| 3 | tap | C 가 직전 분류를 '오분류'로 표시하고 기록 (AI-6). B 에도 GESTURE(3) 로 알려서 B 의 로그에 남는다 |

### EVENT 의 ref_seq (AI-6)

`ref_seq` = **B 가 보낸 REQ_CLASSIFY 의 SEQ**. A 의 `logs/classify_*.csv` 의 `req_seq` 열과 같은 값이므로,
C 의 tap 로그(`TAP ref_seq=…`)와 A 의 분류 로그를 이 값으로 합쳐 혼동행렬을 만든다. `latency_ms` = B 가 REQ 를 보낸 뒤 RESULT 를 받을 때까지.

## 확장 기능 메시지

### 확장1 — 조도 안정화 (LED_BOOST, 0x20)
- B 가 조도 ADC(값이 클수록 어둡다)가 기준(`light_normal`, 처음 2200)+100 보다 크면 '저조도'로 보고 백색 LED 듀티를 20ms 마다 10% 씩 올린다.
  ADC 가 기준 이하가 될 때까지의 시간을 `recover_ms` 로 재서 C 에 보낸다. **성공 기준: recover_ms ≤ 500, 10회 중 10회.**
- mode: 0 = 정상 복귀(LED 가 꺼짐), 1 = 저조도 자동 보정(recover_ms 의미 있음), 2 = A 가 UNKNOWN 을 보내서 기준을 한 단계 올림.
- UNKNOWN 이 올 때마다 기준이 100 낮아진다(=더 밝게 요구). 처음 값에서 ±600 까지만.

### 확장2 — IMU 원격 튜닝 (REMOTE_TUNE, 0x21)
- C 의 shake 제스처 → `target`, `delta(±1)` 를 B 에 보낸다. **성공 기준: 보낸 뒤 ACK 까지 ≤ 300ms, 10회 중 9회 이상.**

| target | 바꾸는 것 | delta +1 의 의미 | 범위 | 누가 처리 |
|---|---|---|---|---|
| 1 | 조도 기준(light_normal) | ADC 기준 -100 (더 밝게) | 처음값 ±600 | B |
| 2 | 서보 각도 오프셋 | +1° | ±5° | B |
| 3 | AI 임계값 τ | +5%p | 50~95% | **A** (B 가 중계) |

- target 3: B 가 A 에 보내고(100ms, 재전송 없이), **A 가 τ 를 바꾼 뒤 ACK** 하면 B 가 C 에 ACK 한다.
  A 가 응답하지 않으면 B 는 C 에 NACK 을 보낸다. 그래서 C 가 받은 ACK 는 "τ 가 실제로 바뀌었다"는 뜻이다.
- C 는 한쪽으로만 가다 한계에 갇히지 않게, 누적 단계가 끝에 닿으면 delta 의 부호를 뒤집는다.
- A 의 변경 기록: `logs/tune_*.csv`. B: `logs/node_b_*.csv` 의 `TUNE`. C: `logs/node_c_*.csv` 의 `EXT2_REMOTE_TUNE`.

## 동작 규칙

1. **수신(COM-2)**: 바이트를 버퍼에 모은 뒤 `AA 55` 헤더에 맞춰 동기화한다. 쪼개져 온 패킷은 나머지가 올 때까지 기다리고, 붙어서 온 패킷은 차례로 처리한다. 체크섬이 틀리면 **NACK(대상 SEQ=틀린 프레임의 SEQ)** 을 보낸다. 덜 온 프레임을 50ms 기다려도 안 오면 그 헤더는 버리고 다시 동기화한다.
2. **재전송(COM-3)**: ACK 가 필요한 메시지는 **300ms 안에 ACK 가 없으면 최대 2번 다시 보낸다**(총 3번, 같은 SEQ). NACK 을 받아도 다시 보낸다. **같은 SEQ 가 다시 오면 처리하지 않고 ACK 만 보낸다.**
3. **하트비트(COM-4)**: 두 링크 모두 1초마다 HEARTBEAT 를 주고받는다. 3번 연속 안 오면(3초) Node B 가 FAULT 로 전이한다. 연결된 적이 없는 링크는 FAULT 를 만들지 않고, 한 번 연결됐다가 끊기면 FAULT 이다.
4. **분류 흐름**: B 가 REQ_CLASSIFY 를 보낸다 → A 가 촬영, 전처리, 추론 → A 가 RESULT 를 보낸다 → B 가 ACK 를 보낸다 → B 가 EVENT 를 C 에 보낸다. REQ_CLASSIFY 는 ACK 를 쓰지 않는다.
5. **결함 주입(COM-5)**: C 가 비트 반전, 바이트 삭제, 헤더 손상, 체크섬 오류 네 가지로 프레임을 깨뜨려 보낸다(메뉴 4, 6). 손상 패킷으로 B 의 서보가 움직이면 오동작이다.
6. **모르는 메시지**: 각 노드는 모르는 TYPE 을 다른 링크로 중계하지 않고 로그만 남긴다.

## 구현에서 정한 것

- `RESULT.infer_ms` = **전처리 + 모델 추론** 시간(ms). 촬영 시간은 A 의 CSV 로그에 따로 남는다.
- `RESULT.conf` = 모델이 고른 클래스의 확률 × 100 (정수). `conf < τ` 이면 class_id 를 0xFF(UNKNOWN) 로 보낸다. τ 는 AI-5 에서 정하기 전까지 임시 70.
- ACK/NACK 프레임도 자신의 SEQ 를 가진다(보내는 쪽의 순번). 그 PAYLOAD 가 "대상 SEQ".
- B 의 SEQ 는 링크마다 따로 센다(링크 객체가 각자 가진다).
- 조도(`light_adc`)가 낮아도 A 는 경고만 하고 분류는 계속한다 (`main.py --light-warn N` 으로 경고 기준을 정한다).
- A 는 REQ_CLASSIFY 의 중복을 걸러내지 않는다(ACK 가 없는 메시지라 B 가 재전송하지 않는다고 가정).
- `manual_ack`: REMOTE_TUNE 은 링크가 자동으로 ACK 하지 않고, 받은 프로그램이 '처리한 뒤' `link.ack(seq)` 를 부른다.
