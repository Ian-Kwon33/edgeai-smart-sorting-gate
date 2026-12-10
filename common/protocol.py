"""
protocol.py — 노드 간 UART 패킷 규칙 (PBL 문서 4.6절, COM-1~4) · 모든 노드가 같은 규칙을 쓴다
==========================================================================
프레임 :  0xAA 0x55 | LEN | TYPE | SEQ | PAYLOAD ... | CHKSUM
  LEN    : TYPE 부터 PAYLOAD 끝까지의 바이트 수 (TYPE 1 + SEQ 1 + PAYLOAD n = n + 2)
  SEQ    : 0~255 순환 (보내는 쪽이 메시지마다 1씩 올린다)
  CHKSUM : LEN 부터 PAYLOAD 끝까지 모든 바이트의 합 & 0xFF
  PAYLOAD 의 숫자는 모두 Big-endian

  예) RESULT(class_id=1, conf=92, infer_ms=8), SEQ=5
      AA 55 06 02 05 01 5C 00 08 72

  python3 protocol.py        # 자체 점검 (쪼개진 패킷, 붙은 패킷, 체크섬 오류)

이 파일(코드)과 protocol.md(설명)는 함께 고친다. 메시지를 바꾸면 두 파일 모두.
"""
import struct
import time

STALE_S = 0.05                # 덜 온 프레임을 이만큼 기다려도 안 오면 버린다 (64바이트 전송이 약 6ms)
HEADER = b"\xAA\x55"
BAUD = 115200
MAX_LEN = 64                  # 이보다 큰 LEN 은 잡음으로 보고 버린다

# ── TYPE ──
REQ_CLASSIFY = 0x01           # B → A   trigger(u8) light_adc(u16)
RESULT = 0x02                 # A → B   class_id(u8) conf(u8) infer_ms(u16)       ACK 필요
GESTURE = 0x03                # C → B   gesture_id(u8) prob(u8)                   ACK 필요
CAL_SET = 0x04                # C → B   pulse_us(u16)                             ACK 필요
CAL_COEF = 0x05               # C → B   slope(i32) intercept(i32)  (×1000)        ACK 필요
STATUS = 0x06                 # B → A,C state(u8) angle(i8) pot_adc(u16)
EVENT = 0x07                  # B → C   ref_seq(u8) class_id(u8) conf(u8) latency_ms(u16)
HEARTBEAT = 0x0E              # 양방향   uptime_s(u16)   1초마다
ACK = 0x0F                    # 양방향   대상 SEQ(u8)
NACK = 0x10                   # 양방향   대상 SEQ(u8)
# ── 팀 확장용 (0x20~0x2F) ──
LED_BOOST = 0x20              # B → C   mode(u8) duty_pct(u8) light_adc(u16) recover_ms(u16)   확장1: 조도 안정화   ACK 필요
REMOTE_TUNE = 0x21            # C → B (target 3 이면 B → A 로 중계)  target(u8) delta(i8)       확장2: 원격 튜닝    ACK 필요
SERVO_TEST = 0x22             # C → B   angle(i16)   범위(±40°) 밖 지령 시험용 (ACT-2)                          ACK 필요
ACK_REQUIRED = {RESULT, GESTURE, CAL_SET, CAL_COEF, LED_BOOST, REMOTE_TUNE, SERVO_TEST}
ACK_TIMEOUT_S = 0.3           # COM-3 : 300ms 안에 ACK 가 없으면
MAX_RETRIES = 2               #         최대 2번 다시 보낸다
HEARTBEAT_PERIOD_S = 1.0      # COM-4
HEARTBEAT_MISS = 3            #         3번 연속 없으면 B 가 FAULT

NAMES = {REQ_CLASSIFY: "REQ_CLASSIFY", RESULT: "RESULT", GESTURE: "GESTURE", CAL_SET: "CAL_SET", CAL_COEF: "CAL_COEF",
         STATUS: "STATUS", EVENT: "EVENT", HEARTBEAT: "HEARTBEAT", ACK: "ACK", NACK: "NACK",
         LED_BOOST: "LED_BOOST", REMOTE_TUNE: "REMOTE_TUNE", SERVO_TEST: "SERVO_TEST"}

# ── class_id / trigger ──
CLASS_EMPTY = 0xFE
CLASS_UNKNOWN = 0xFF
TRIGGER_JOYSTICK = 0
TRIGGER_AUTO = 1

# ── 제스처 번호 (IMU-3 : idle / shake / circle / tap) ──
G_IDLE, G_CIRCLE, G_SHAKE, G_TAP = 0, 1, 2, 3
GESTURE_NAMES = {G_IDLE: "idle", G_CIRCLE: "circle", G_SHAKE: "shake", G_TAP: "tap"}
#   circle : B 를 IDLE → READY 로 (GESTURE 패킷)            tap : 직전 분류를 '오분류'로 표시 (C 가 기록, B 에도 알림)
#   shake  : 확장2 원격 튜닝 (GESTURE 대신 REMOTE_TUNE 패킷을 보낸다)

# ── 확장 : REMOTE_TUNE 의 target ──
TUNE_LIGHT = 1                # B 의 목표 조도 기준(LIGHT_NORMAL). delta +1 = 더 밝게 = ADC 기준 -100
TUNE_SERVO_OFFSET = 2         # B 의 서보 각도 오프셋(°). delta +1 = +1°  (±5° 로 제한)
TUNE_TAU = 3                  # A 의 UNKNOWN 판정 임계값 τ(%). delta +1 = +5%p  (50~95% 로 제한)
TAU_MIN, TAU_MAX, TAU_STEP, TAU_DEFAULT = 50, 95, 5, 70

# ── 확장 : LED_BOOST 의 mode ──
LED_NORMAL = 0                # 정상 복귀
LED_LOW_LIGHT = 1             # 저조도 자동 보정
LED_UNKNOWN_RAISE = 2         # A 가 UNKNOWN 을 보내서 목표 조도 기준을 한 단계 올림

# ── B 의 FSM 상태 번호 (STATUS 패킷의 state) ──
STATE_IDS = {"IDLE": 0, "READY": 1, "WAIT_RESULT": 2, "SORTING": 3, "MANUAL": 4, "E_STOP": 5, "FAULT": 6}


def build(type_, seq, payload=b""):
    """프레임 한 개를 만든다"""
    body = bytes([type_, seq & 0xFF]) + bytes(payload)
    length = len(body)
    assert length <= 255, "페이로드가 너무 길다"
    return HEADER + bytes([length]) + body + bytes([(length + sum(body)) & 0xFF])


class Parser:
    """바이트가 들어오는 대로 쌓아 두고, 헤더에 맞춰 프레임을 꺼낸다 (COM-2).
    쪼개진 패킷은 다음 바이트가 올 때까지 기다리고, 붙어서 온 패킷은 차례로 꺼낸다.
    체크섬이 틀리면 {"kind": "badsum", "seq": SEQ} 를 돌려주고 헤더 한 바이트만 버린 뒤 다시 동기화한다."""

    def __init__(self):
        self.buf = bytearray()
        self.bad = 0                  # 버린 잡음·오류 프레임 수
        self.last_rx = 0.0

    def feed(self, data=b"", now=None):
        """data : 새로 받은 바이트 (없으면 b"" 로 불러서 시간만 알려 준다)
        now  : 현재 시각(초). LEN 이 깨져서 '덜 온 프레임'을 기다리는 중인데 STALE_S 동안 아무 바이트도
               안 오면, 그 헤더는 가짜였다고 보고 한 바이트를 버린 뒤 다시 동기화한다."""
        now = time.monotonic() if now is None else now
        if data:
            self.buf += data
            self.last_rx = now
        elif self.buf and now - self.last_rx > STALE_S:
            del self.buf[:1]
            self.bad += 1
            self.last_rx = now
        events = []
        while True:
            i = self.buf.find(HEADER)
            if i < 0:                                              # 헤더가 아직 없다 (0xAA 하나는 남겨 둔다)
                keep = 1 if self.buf.endswith(b"\xAA") else 0
                self.bad += len(self.buf) - keep
                del self.buf[:len(self.buf) - keep]
                break
            if i > 0:
                self.bad += i
                del self.buf[:i]
            if len(self.buf) < 3:
                break
            length = self.buf[2]
            if length < 2 or length > MAX_LEN:                     # 말이 안 되는 길이 → 헤더가 아니었다
                self.bad += 1
                del self.buf[:1]
                continue
            total = 3 + length + 1
            if len(self.buf) < total:                              # 아직 덜 왔다
                break
            body = bytes(self.buf[3:3 + length])
            if (length + sum(body)) & 0xFF != self.buf[total - 1]:
                events.append({"kind": "badsum", "seq": body[1]})
                self.bad += 1
                del self.buf[:1]
                continue
            events.append({"kind": "frame", "type": body[0], "seq": body[1], "payload": body[2:]})
            del self.buf[:total]
        return events


# ── 페이로드 만들기 / 풀기 (Big-endian) ──
def pack_req(trigger, light_adc):
    return struct.pack(">BH", trigger, light_adc)


def unpack_req(pl):
    return struct.unpack(">BH", pl[:3])


def pack_result(class_id, conf, infer_ms):
    return struct.pack(">BBH", class_id, conf, min(infer_ms, 0xFFFF))


def unpack_result(pl):
    return struct.unpack(">BBH", pl[:4])


def pack_status(state, angle, pot_adc):
    return struct.pack(">BbH", state, angle, pot_adc)


def unpack_status(pl):
    return struct.unpack(">BbH", pl[:4])


def pack_gesture(gesture_id, prob_pct):
    return struct.pack(">BB", gesture_id, max(0, min(100, int(prob_pct))))


def unpack_gesture(pl):
    """gesture_id, prob(%) — 옛 1바이트 형식이 와도 prob=100 으로 받아 준다"""
    if len(pl) >= 2:
        return struct.unpack(">BB", pl[:2])
    return pl[0], 100


def pack_cal_set(pulse_us):
    return struct.pack(">H", pulse_us)


def unpack_cal_set(pl):
    return struct.unpack(">H", pl[:2])[0]


def pack_cal_coef(slope, intercept):
    """slope(us/°), intercept(us) 를 ×1000 해서 int32 로 보낸다"""
    return struct.pack(">ii", int(round(slope * 1000)), int(round(intercept * 1000)))


def unpack_cal_coef(pl):
    s, i = struct.unpack(">ii", pl[:8])
    return s / 1000.0, i / 1000.0


def pack_event(ref_seq, class_id, conf, latency_ms):
    return struct.pack(">BBBH", ref_seq & 0xFF, class_id, conf, min(latency_ms, 0xFFFF))


def unpack_event(pl):
    return struct.unpack(">BBBH", pl[:5])


def pack_led_boost(mode, duty_pct, light_adc, recover_ms):
    return struct.pack(">BBHH", mode, max(0, min(100, int(duty_pct))), int(light_adc), min(int(recover_ms), 0xFFFF))


def unpack_led_boost(pl):
    return struct.unpack(">BBHH", pl[:6])


def pack_tune(target, delta):
    return struct.pack(">Bb", target, delta)


def unpack_tune(pl):
    return struct.unpack(">Bb", pl[:2])


def pack_servo_test(angle):
    return struct.pack(">h", angle)


def unpack_servo_test(pl):
    return struct.unpack(">h", pl[:2])[0]


def pack_heartbeat(uptime_s):
    return struct.pack(">H", uptime_s & 0xFFFF)


def unpack_heartbeat(pl):
    return struct.unpack(">H", pl[:2])[0]


def describe(frame):
    """파서가 돌려준 frame 을 사람이 읽을 문장으로"""
    name = NAMES.get(frame["type"], hex(frame["type"]))
    return f"{name} seq={frame['seq']} payload={frame['payload'].hex(' ')}"


if __name__ == "__main__":
    # ── 자체 점검 ──
    f = build(RESULT, 5, pack_result(1, 92, 8))
    assert f.hex(" ").upper() == "AA 55 06 02 05 01 5C 00 08 72", f.hex(" ")      # 문서의 예와 같아야 한다
    p = Parser()
    ev = p.feed(f)
    assert ev == [{"kind": "frame", "type": RESULT, "seq": 5, "payload": bytes([1, 92, 0, 8])}]
    assert unpack_result(ev[0]["payload"]) == (1, 92, 8)
    # 한 바이트씩 쪼개서 와도 같은 결과
    p, out = Parser(), []
    for b in f:
        out += p.feed(bytes([b]))
    assert len(out) == 1 and out[0]["seq"] == 5
    # 여러 개가 붙어서 오고 앞뒤에 잡음이 있어도 모두 꺼낸다
    two = b"\x00\x11" + build(HEARTBEAT, 1, pack_heartbeat(7)) + build(REQ_CLASSIFY, 2, pack_req(0, 1234)) + b"\xAA"
    out = Parser().feed(two)
    assert [e["type"] for e in out] == [HEARTBEAT, REQ_CLASSIFY] and unpack_req(out[1]["payload"]) == (0, 1234)
    # 체크섬이 틀린 프레임은 badsum, 바로 뒤의 정상 프레임은 살아남는다
    bad = bytearray(build(RESULT, 9, pack_result(2, 50, 5)))
    bad[5] ^= 0xFF
    out = Parser().feed(bytes(bad) + build(ACK, 3, bytes([9])))
    assert out[0] == {"kind": "badsum", "seq": 9} and out[1]["type"] == ACK
    # 10% 로 비트 하나를 뒤집어도 (1) 정상 프레임은 하나도 빠지지 않고 (2) 깨진 프레임은 하나도 정상으로 받지 않는다
    import random
    random.seed(0)
    p, t = Parser(), 0.0
    sent_good, corrupted, got = [], [], []
    for n in range(2000):                                      # HEARTBEAT 의 uptime 자리에 n 을 실어 보낸다
        data = bytearray(build(HEARTBEAT, n & 0xFF, pack_heartbeat(n)))
        if random.random() < 0.1:
            data[random.randrange(len(data))] ^= 1 << random.randrange(8)
            corrupted.append(n)
        else:
            sent_good.append(n)
        t += 0.01
        evs = p.feed(bytes(data), now=t)
        evs += p.feed(b"", now=t + 0.06)                       # 잠깐 조용해진 상황 → 멈춘 파서를 풀어 준다
        got += [unpack_heartbeat(e["payload"]) for e in evs if e["kind"] == "frame"]
    missed = sorted(set(sent_good) - set(got))
    accepted_bad = sorted(set(got) & set(corrupted))
    print(f"비트 오류 10%: 정상 {len(sent_good)}개 중 놓친 것 {len(missed)}개, 깨진 {len(corrupted)}개 중 정상으로 받은 것 {len(accepted_bad)}개")
    assert not missed and not accepted_bad, (missed[:5], accepted_bad[:5])
    # 확장 메시지: 만들고 다시 풀면 같은 값, 길이는 문서와 같다
    assert unpack_gesture(pack_gesture(G_CIRCLE, 93)) == (G_CIRCLE, 93) and len(pack_gesture(1, 93)) == 2
    assert unpack_gesture(bytes([3])) == (3, 100)                          # 옛 1바이트 형식도 받아 준다
    assert unpack_cal_coef(pack_cal_coef(11.111, 1500.0)) == (11.111, 1500.0)
    assert unpack_event(pack_event(7, 1, 92, 345)) == (7, 1, 92, 345) and len(pack_event(7, 1, 92, 345)) == 5
    assert unpack_led_boost(pack_led_boost(1, 60, 2900, 320)) == (1, 60, 2900, 320) and len(pack_led_boost(1, 60, 2900, 320)) == 6
    assert unpack_tune(pack_tune(TUNE_TAU, -1)) == (TUNE_TAU, -1) and len(pack_tune(3, 1)) == 2
    assert unpack_servo_test(pack_servo_test(-250)) == -250
    assert unpack_cal_set(pack_cal_set(1500)) == 1500
    f = build(REMOTE_TUNE, 9, pack_tune(TUNE_TAU, 1))
    assert f.hex(" ").upper() == "AA 55 04 21 09 03 01 32", f.hex(" ")        # LEN=4, 합 = 04+21+09+03+01 = 0x32
    print("자체 점검 통과")
