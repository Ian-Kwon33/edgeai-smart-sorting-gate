"""
node_b_main.py — Node B (제어 허브): 조이스틱·조도센서·서보·FSM, A 와 C 두 UART 링크의 중계
==========================================================================
  진짜 보드 :  python3 node_b_main.py
  컴퓨터 시험:  python3 node_b_main.py --sim --sim-ctl ctl.json --port-a listen://127.0.0.1:5001 --port-c listen://127.0.0.1:5002

팀원이 쓰던 B 코드를 바탕으로, 팀이 정한 통신 규칙(common/protocol.py)에 맞춰 다음을 고쳤다.
  - 통신은 common/uart_link.py 를 쓴다 : 하트비트(1초), ACK/NACK, 300ms·2번 재전송, 같은 SEQ 한 번만 처리
  - 제스처(C→B): circle=IDLE→READY, tap=기록(오분류 표시는 C 가 한다), shake 는 GESTURE 대신 REMOTE_TUNE 으로 온다
  - 분류 결과(A→B) 를 EVENT(0x07) 로 C 에 알린다  (ref_seq = 내가 보낸 REQ_CLASSIFY 의 SEQ)
  - 확장1 (조도 안정화): 어두워지면 백색 LED 를 올리고, 기준 이상으로 밝아질 때까지 걸린 시간을 LED_BOOST(0x20) 로 C 에 보낸다
  - 확장2 (원격 튜닝): C 의 REMOTE_TUNE(0x21). target 1·2 는 B 안에서 바로 반영, target 3(τ) 은 A 에 보내고 A 가 ACK 하면 C 에 ACK
  - CAL_SET 으로 펄스를 직접 줘도 서보 상태가 어긋나지 않게 고쳤고, CAL_COEF 는 실제 서보 각도 계산에 적용한다
  - FSM 전이와 모든 통신 사건을 logs/node_b_*.csv 에 남긴다 (SYS-1, SYS-4)

조이스틱: 아래 1초 유지=START/STOP, 위로 밀기=CHECK(분류 요청), 좌우=MANUAL 서보, 버튼=E-STOP, 버튼 2초 유지=RESET
"""
import argparse
import csv
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import protocol as P  # noqa: E402
from uart_link import UartLink  # noqa: E402

ap = argparse.ArgumentParser(description="Node B")
ap.add_argument("--sim", action="store_true", help="하드웨어 없이 컴퓨터에서 시험 (센서 값은 --sim-ctl 의 JSON)")
ap.add_argument("--sim-ctl", default=None, help="--sim 에서 센서 값을 읽을 JSON 파일")
ap.add_argument("--port-a", default="/dev/ttyAMA0", help="Node A 와 연결된 UART (L1)")
ap.add_argument("--port-c", default="/dev/ttyAMA2", help="Node C 와 연결된 UART (L2)")
ap.add_argument("--log-dir", default=os.path.join(HERE, "..", "logs"))
ap.add_argument("--run-seconds", type=float, default=0, help="이 시간이 지나면 끝낸다 (0 이면 계속)")
ap.add_argument("--quiet", action="store_true", help="상태 줄을 출력하지 않는다")
ap.add_argument("--verbose", action="store_true", help="주고받는 패킷을 모두 출력")
args = ap.parse_args()

# ============================================================
# 1. 설정값
# ============================================================
JOY_Y_CH, JOY_X_CH, LIGHT_CH = 1, 2, 3     # MCP3208 채널
JOY_LOW, JOY_HIGH = 500, 3500              # 조이스틱 방향 판정 (기존 실측값)

LIGHT_NORMAL0 = 2200                       # 정상 조도 기준 (ADC 가 클수록 어둡다). 원격 튜닝으로 바뀐다
LIGHT_MARGIN = 100                         # 기준보다 이만큼 더 어두워지면 '저조도'로 보고 LED 를 올린다
LIGHT_STEP = 100                           # 튜닝·UNKNOWN 때 기준을 한 번에 바꾸는 크기
LIGHT_RANGE = 600                          # 기준은 처음값에서 ±600 까지만
LED_UP = 0.10                              # 저조도일 때 루프(20ms)마다 올리는 듀티
LED_DOWN = 0.01                            # 충분히 밝을 때 루프마다 내리는 듀티
LED_DOWN_BAND = 400                        # 기준보다 이만큼 더 밝아야 LED 를 내리기 시작 (깜빡임 방지)

LOOP_DT = 0.02
RESULT_TIMEOUT = 3.0                       # REQ 후 RESULT 를 이 시간 안에 못 받으면 FAULT
SORT_HOLD = 1.0                            # 게이트를 돌린 뒤 이 시간 있다가 0° 로 복귀
STATUS_PERIOD = 1.0                        # STATUS 패킷을 A, C 에 보내는 간격
SERVO_LIMIT = 40                           # 서보 각도 제한 ±40° (ACT-2)
PULSE_MIN, PULSE_MAX = 1100, 1900
OFFSET_LIMIT = 5                           # 서보 오프셋 튜닝 범위 ±5°

CLASS_ANGLES = {0: -40, 1: 0, 2: 40}       # snack / can / box → 게이트 각도

IDLE, READY, WAIT_RESULT, SORTING, MANUAL, E_STOP, FAULT = (
    "IDLE", "READY", "WAIT_RESULT", "SORTING", "MANUAL", "E_STOP", "FAULT")

# ============================================================
# 2. 전역 상태
# ============================================================
state = IDLE
angle = 0                                  # 지금 명령한 게이트 각도
servo_active = False
current_pulse = None                       # 지금 서보에 주고 있는 펄스(us)
cal_slope, cal_icpt = 10.0, 1500.0         # 펄스 = slope × 각도 + icpt  (CAL_COEF 로 바뀐다)
servo_offset = 0                           # 각도 오프셋(°) (REMOTE_TUNE target 2)
light_normal = LIGHT_NORMAL0               # 조도 기준 (REMOTE_TUNE target 1, A 가 UNKNOWN 이면 올라간다)
light_adc = 0.0
led_duty = 0.0                             # 백색 LED 듀티 0~1
low_since = None                           # 저조도가 시작된 시각
boost_pending = False                      # 저조도 보정이 진행 중이고 아직 회복 시간을 못 보냈다
boost_active = False                       # LED 를 올려 둔 상태
last_recover_ms = 0

sort_deadline = None
result_deadline = None
req_seq = None                             # 마지막 REQ_CLASSIFY 의 SEQ (EVENT 의 ref_seq)
req_time = None
bottom_since = None
bottom_triggered = False
last_y = "CENTER"
button_since = None
button_reset_done = False

link_a = None
link_c = None
log_lock = threading.Lock()

# ============================================================
# 3. 하드웨어, 로그
# ============================================================
if args.sim:
    from hw import SimHardware
    hw = SimHardware(args.sim_ctl)
else:
    from hw import RealHardware
    hw = RealHardware()

os.makedirs(args.log_dir, exist_ok=True)
log_path = os.path.join(args.log_dir, time.strftime("node_b_%Y%m%d_%H%M%S.csv"))
log_file = open(log_path, "w", newline="", encoding="utf-8")
log_writer = csv.writer(log_file)
log_writer.writerow(["time", "state", "event", "detail"])


def log_event(event, detail=""):
    """CSV 에 한 줄 (시각, 그때의 FSM 상태, 사건, 자세한 내용)"""
    with log_lock:
        log_writer.writerow([time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}", state, event, detail])
        log_file.flush()


# ============================================================
# 4. FSM · LED
# ============================================================
def update_status_led():
    hw.set_status_leds(state == READY, state in (E_STOP, FAULT))


def change_state(new_state, cause=""):
    """상태를 바꾸고 전이를 로그에 남긴다 (SYS-1)"""
    global state
    old = state
    state = new_state
    update_status_led()
    log_event("FSM", f"{old}->{new_state} {cause}".strip())
    print(f"\n[FSM] {old} → {new_state} {cause}".rstrip())


# ============================================================
# 5. 서보
# ============================================================
def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def angle_to_pulse(deg):
    """각도 → 펄스(us). 보정계수(CAL_COEF)와 오프셋(튜닝)을 반영"""
    return int(round(clamp(cal_slope * (deg + servo_offset) + cal_icpt, PULSE_MIN, PULSE_MAX)))


def servo_start():
    global servo_active
    if servo_active:
        return
    hw.servo_start()
    servo_active = True
    print("[SERVO] PWM 시작")


def servo_stop():
    global servo_active, current_pulse
    if servo_active:
        hw.servo_stop()
    servo_active = False
    current_pulse = None


def servo_set_angle(target, force=False):
    """게이트 각도 지령. 범위(±40°)를 벗어나면 실행하지 않고 로그에 남긴다 (ACT-2)"""
    global angle, current_pulse
    if state in (E_STOP, FAULT):
        return False
    target = int(target)
    if not -SERVO_LIMIT <= target <= SERVO_LIMIT:
        print(f"[SERVO] 범위 초과 지령 거부: {target}°")
        log_event("SERVO_REJECT", f"angle={target} (허용 ±{SERVO_LIMIT})")
        return False
    pulse = angle_to_pulse(target)
    if servo_active and pulse == current_pulse and not force:   # 각도 변수가 아니라 실제 펄스로 비교한다
        angle = target
        return True
    servo_start()
    hw.servo_set_pulse(pulse)
    angle, current_pulse = target, pulse
    print(f"[SERVO] 각도 {angle:+d}° | 펄스 {pulse}us")
    log_event("SERVO", f"angle={angle} pulse={pulse}")
    return True


def servo_set_pulse_raw(pulse_us):
    """보정용(CAL_SET): 각도 계산을 거치지 않고 펄스를 직접 준다"""
    global current_pulse
    servo_start()
    hw.servo_set_pulse(pulse_us)
    current_pulse = pulse_us


# ============================================================
# 6. 확장1: 조도 안정화
# ============================================================
def report_led(mode, duty_pct, adc, recover_ms):
    """LED_BOOST 를 C 에 보낸다. 기다리지 않고 따로 보내서 제어 루프가 멈추지 않게 한다"""
    if link_c is None:
        return

    def done(r):
        log_event("LED_BOOST_TX", f"mode={mode} duty={duty_pct}% adc={int(adc)} recover_ms={recover_ms} "
                                  f"ack={r['ok']} tries={r['tries']}")
    link_c.send_async(P.LED_BOOST, P.pack_led_boost(mode, duty_pct, adc, recover_ms), need_ack=True, callback=done)


def update_light(now, adc):
    """기준(light_normal)보다 어두워지면 LED 를 단계적으로 올리고, 기준 이상으로 밝아질 때까지의 시간을 잰다.
    밝아진 뒤에는 LED 를 천천히 내려서 정상으로 돌아간다. 돌려주는 값은 LED 듀티(%)."""
    global led_duty, low_since, boost_pending, boost_active, last_recover_ms
    # 보정을 시작하는 기준(기준+MARGIN 초과)과 끝내는 기준(기준 이하)이 다르므로, 이미 보정 중이면 기준 이하가 될 때까지 계속 올린다
    if adc > light_normal + LIGHT_MARGIN or (boost_pending and adc > light_normal):
        if low_since is None:
            low_since = now
            boost_pending = True
            boost_active = True
            log_event("LOW_LIGHT", f"adc={int(adc)} > 기준 {light_normal}+{LIGHT_MARGIN}")
            print(f"\n[경고] 조도 낮음 (조도값 {int(adc)} > 기준 {light_normal}+{LIGHT_MARGIN})")   # ADC-5 경고
        led_duty = min(1.0, led_duty + LED_UP)
    elif adc <= light_normal:                                   # 기준 이상으로 밝다
        if boost_pending and low_since is not None:
            last_recover_ms = int((now - low_since) * 1000)
            boost_pending = False
            ok = last_recover_ms <= 500
            print(f"\n[LIGHT] 저조도 회복 {last_recover_ms}ms ({'PASS' if ok else 'FAIL'} ≤500ms) | LED {led_duty * 100:.0f}%")
            log_event("LIGHT_RECOVER", f"recover_ms={last_recover_ms} duty={led_duty * 100:.0f}% pass={ok}")
            report_led(P.LED_LOW_LIGHT, led_duty * 100, adc, last_recover_ms)
        if adc < light_normal - LED_DOWN_BAND and led_duty > 0:
            led_duty = max(0.0, led_duty - LED_DOWN)
            if led_duty == 0.0 and boost_active:                # LED 가 꺼졌다 = 정상 복귀
                boost_active = False
                low_since = None
                log_event("LIGHT_NORMAL", f"adc={int(adc)}")
                report_led(P.LED_NORMAL, 0, adc, last_recover_ms)
    hw.set_white_led(led_duty)
    return led_duty * 100


def raise_light_target(cause):
    """목표 조도를 한 단계 올린다 (= ADC 기준을 LIGHT_STEP 만큼 낮춘다). 돌려주는 값은 바뀌었는지"""
    global light_normal
    new = clamp(light_normal - LIGHT_STEP, LIGHT_NORMAL0 - LIGHT_RANGE, LIGHT_NORMAL0 + LIGHT_RANGE)
    changed = new != light_normal
    light_normal = new
    log_event("LIGHT_TARGET", f"기준 {light_normal} ({cause})")
    return changed


# ============================================================
# 7. 비상정지 · 버튼
# ============================================================
def emergency_stop():
    global sort_deadline, result_deadline, bottom_since, bottom_triggered
    if state == E_STOP:
        return
    sort_deadline = result_deadline = None
    bottom_since = None
    bottom_triggered = False
    change_state(E_STOP, "(버튼)")
    servo_stop()
    print("[E-STOP] 비상정지 작동")


def links_dead():
    """한 번 연결됐다가 하트비트가 끊긴 링크가 있는가"""
    return [n for n, lk in (("A", link_a), ("C", link_c)) if lk is not None and lk.peer_seen() and not lk.peer_alive()]


def reset_emergency():
    if state not in (E_STOP, FAULT):
        return
    dead = links_dead()
    if dead:
        print(f"[RESET] 통신 단선 상태입니다 (Node {', '.join(dead)}).")
        log_event("RESET_REFUSED", f"dead={dead}")
        return
    change_state(IDLE, "(RESET)")
    servo_start()
    servo_set_angle(0)
    print("[RESET] 비상정지 해제")


def poll_button(now):
    global button_since, button_reset_done
    if hw.button_pressed():
        if button_since is None:
            button_since = now
            button_reset_done = False
            emergency_stop()
        elif not button_reset_done and now - button_since >= 2.0:
            button_reset_done = True
    else:
        if button_reset_done:
            reset_emergency()
        button_since = None
        button_reset_done = False


# ============================================================
# 8. Node A 분류 요청 · 결과
# ============================================================
def request_classification(cause):
    global result_deadline, req_seq, req_time
    if state != READY:
        return
    if link_a is None or link_a.closed:
        print("[CHECK] Node A 링크가 없어 분류를 요청하지 못했다")
        log_event("CHECK_FAIL", "Node A 링크 없음")
        return
    r = link_a.send(P.REQ_CLASSIFY, P.pack_req(P.TRIGGER_JOYSTICK, int(light_adc)))
    req_seq, req_time = r["seq"], time.perf_counter()
    result_deadline = time.monotonic() + RESULT_TIMEOUT
    log_event("REQ_TX", f"seq={req_seq} light={int(light_adc)} {cause}")
    change_state(WAIT_RESULT, f"(REQ seq={req_seq})")
    print("[CHECK] Node A 분류 요청")


def handle_result(msg):
    global sort_deadline, result_deadline
    pl = msg["payload"]
    if len(pl) != 4:
        print("[RESULT] 잘못된 데이터 길이")
        log_event("RESULT_BAD", f"len={len(pl)}")
        return
    class_id, conf, infer_ms = P.unpack_result(pl)
    latency_ms = int((time.perf_counter() - req_time) * 1000) if req_time is not None else 0
    print(f"[RESULT] class={class_id:#04x} | confidence={conf}% | inference={infer_ms}ms | REQ→RESULT {latency_ms}ms")
    log_event("RESULT_RX", f"class={class_id:#04x} conf={conf} infer_ms={infer_ms} latency_ms={latency_ms} seq={msg['seq']}")
    if state != WAIT_RESULT:
        print("[RESULT] 현재 상태에서 처리할 수 없음")
        log_event("RESULT_IGNORED", f"state={state}")
        return
    result_deadline = None
    if link_c is not None and req_seq is not None:              # C 에게 EVENT 로 알린다 (AI-6 혼동행렬용)
        link_c.send(P.EVENT, P.pack_event(req_seq, class_id, conf, latency_ms))
        log_event("EVENT_TX", f"ref_seq={req_seq} class={class_id:#04x} conf={conf} latency_ms={latency_ms}")
    if class_id == P.CLASS_UNKNOWN:
        print("[RESULT] UNKNOWN → 조명 기준을 한 단계 올린다")
        changed = raise_light_target("A 가 UNKNOWN")
        report_led(P.LED_UNKNOWN_RAISE, led_duty * 100, light_adc, 0)
        if not changed:
            print("[LIGHT] 조명 기준이 이미 한계다")
        servo_set_angle(0)
        change_state(READY, "(UNKNOWN)")
    elif class_id == P.CLASS_EMPTY:
        print("[RESULT] EMPTY")
        servo_set_angle(0)
        change_state(READY, "(EMPTY)")
    elif class_id in CLASS_ANGLES:
        servo_set_angle(CLASS_ANGLES[class_id])
        change_state(SORTING, f"(class {class_id})")
        sort_deadline = time.monotonic() + SORT_HOLD
    else:
        print("[RESULT] 정의되지 않은 클래스")
        change_state(FAULT, f"(알 수 없는 class {class_id})")
        servo_stop()


# ============================================================
# 9. Node C 에서 온 메시지
# ============================================================
def handle_gesture(msg):
    gid, prob = P.unpack_gesture(msg["payload"])
    name = P.GESTURE_NAMES.get(gid, str(gid))
    print(f"\n[GESTURE] {name} ({prob}%)")
    log_event("GESTURE_RX", f"{name} prob={prob}")
    if gid == P.G_CIRCLE and state == IDLE:                     # circle = START (IDLE → READY)
        servo_start()
        servo_set_angle(0)
        change_state(READY, "(circle 제스처)")
    # tap(오분류 표시)은 C 가 기록한다. B 는 로그만 남긴다.


def handle_cal_set(msg):
    pulse = P.unpack_cal_set(msg["payload"])
    if PULSE_MIN <= pulse <= PULSE_MAX and state not in (E_STOP, FAULT):
        servo_set_pulse_raw(pulse)
        print(f"[CAL_SET] {pulse}us")
        log_event("CAL_SET", f"pulse={pulse}")
    else:
        print(f"[CAL_SET] 거부: {pulse}us (허용 {PULSE_MIN}~{PULSE_MAX}, 상태 {state})")
        log_event("CAL_SET_REJECT", f"pulse={pulse}")


def handle_cal_coef(msg):
    global cal_slope, cal_icpt
    slope, icpt = P.unpack_cal_coef(msg["payload"])
    if 5.0 <= slope <= 20.0 and 1300.0 <= icpt <= 1700.0:       # 말이 되는 값만 받는다
        cal_slope, cal_icpt = slope, icpt
        print(f"[CAL_COEF] 펄스 = {slope:.3f} × 각도 + {icpt:.1f}")
        log_event("CAL_COEF", f"slope={slope:.3f} icpt={icpt:.1f}")
        if servo_active:
            servo_set_angle(angle, force=True)
    else:
        print(f"[CAL_COEF] 거부: slope={slope} icpt={icpt}")
        log_event("CAL_COEF_REJECT", f"slope={slope} icpt={icpt}")


def handle_tune(msg):
    """확장2 REMOTE_TUNE. 이 메시지는 manual_ack 라서, 반영이 끝난 뒤에 직접 ACK 한다."""
    global light_normal, servo_offset
    t0 = time.perf_counter()
    target, delta = P.unpack_tune(msg["payload"])
    seq = msg["seq"]
    if target == P.TUNE_LIGHT:                                  # +1 = 더 밝게 = ADC 기준을 낮춤
        light_normal = clamp(light_normal - LIGHT_STEP * delta, LIGHT_NORMAL0 - LIGHT_RANGE, LIGHT_NORMAL0 + LIGHT_RANGE)
        print(f"[TUNE] 조도 기준 → {light_normal}")
        log_event("TUNE", f"target=1 delta={delta:+d} light_normal={light_normal}")
        link_c.ack(seq)
    elif target == P.TUNE_SERVO_OFFSET:
        servo_offset = clamp(servo_offset + delta, -OFFSET_LIMIT, OFFSET_LIMIT)
        print(f"[TUNE] 서보 오프셋 → {servo_offset:+d}°")
        log_event("TUNE", f"target=2 delta={delta:+d} servo_offset={servo_offset}")
        if servo_active:
            servo_set_angle(angle, force=True)
        link_c.ack(seq)
    elif target == P.TUNE_TAU:                                  # τ 는 A 의 몫 → A 에 보내고, A 가 반영한 뒤 ACK 하면 C 에 ACK
        if link_a is None or not link_a.peer_alive():
            print("[TUNE] Node A 연결이 없어 τ 를 못 바꿨다 → NACK")
            log_event("TUNE_FAIL", "target=3 Node A 없음")
            link_c.nack(seq)
            return

        def done(r):
            ms = (time.perf_counter() - t0) * 1000
            log_event("TUNE", f"target=3 delta={delta:+d} A_ack={r['ok']} B_ms={ms:.0f}")
            print(f"[TUNE] τ 튜닝 A 응답 {'OK' if r['ok'] else '없음'} ({ms:.0f}ms)")
            link_c.ack(seq) if r["ok"] else link_c.nack(seq)
        # A 에게는 짧게(100ms, 재전송 없이) 물어본다. 실패하면 C 가 NACK 을 받고 처음부터 다시 보낸다.
        link_a.send_async(P.REMOTE_TUNE, msg["payload"], need_ack=True, ack_timeout=0.1, retries=0, callback=done)
    else:
        print(f"[TUNE] 알 수 없는 target {target} → NACK")
        log_event("TUNE_BAD", f"target={target}")
        link_c.nack(seq)


def handle_servo_test(msg):
    ang = P.unpack_servo_test(msg["payload"])
    log_event("SERVO_TEST", f"angle={ang}")
    servo_set_angle(ang)                                        # 범위 밖이면 servo_set_angle 이 거부하고 로그를 남긴다


def process_message(source, msg):
    t = msg["type"]
    try:
        if source == "A" and t == P.RESULT:
            handle_result(msg)
        elif source == "C" and t == P.GESTURE:
            handle_gesture(msg)
        elif source == "C" and t == P.CAL_SET:
            handle_cal_set(msg)
        elif source == "C" and t == P.CAL_COEF:
            handle_cal_coef(msg)
        elif source == "C" and t == P.REMOTE_TUNE:
            handle_tune(msg)
        elif source == "C" and t == P.SERVO_TEST:
            handle_servo_test(msg)
        else:                                                   # 모르는 메시지는 중계하지 않고 로그만 남긴다
            log_event("UNKNOWN_MSG", f"from {source} type={t:#04x} len={len(msg['payload'])}")
    except Exception as e:                                      # 잘못된 길이 등으로 프로그램이 죽지 않게
        print(f"[UART {source}] 메시지 처리 오류 type={t:#04x}: {e}")
        log_event("MSG_ERROR", f"from {source} type={t:#04x} {e}")
        if msg.get("manual") and link_c is not None:
            link_c.nack(msg["seq"])


def receive_all():
    for source, link in (("A", link_a), ("C", link_c)):
        if link is None:
            continue
        while True:
            msg = link.poll(timeout=0)
            if msg is None:
                break
            process_message(source, msg)


# ============================================================
# 10. 링크 감시
# ============================================================
alive_seen = {"A": None, "C": None}


def check_link():
    """하트비트 상태가 바뀔 때 알려 주고, 연결됐다가 3초 이상 끊기면 FAULT (COM-4)"""
    for name, lk in (("A", link_a), ("C", link_c)):
        if lk is None:
            continue
        alive = lk.peer_alive()
        if alive != alive_seen[name]:
            if alive or alive_seen[name] is not None or lk.peer_seen():
                print(f"\n[UART {name}] 하트비트 {'수신 시작' if alive else '끊김'}")
                log_event("HEARTBEAT", f"Node {name} {'alive' if alive else 'lost'}")
            alive_seen[name] = alive
        if lk.peer_seen() and not alive and state not in (E_STOP, FAULT):
            print(f"\n[FAULT] Node {name} HEARTBEAT TIMEOUT")
            change_state(FAULT, f"(Node {name} 하트비트 3초 없음)")
            servo_stop()


def open_link(port, name, manual=()):
    try:
        lk = UartLink(port, name=name, verbose=args.verbose, manual_ack=manual).start()
        print(f"[UART] 열림: {port} (Node {name}) — 상대 하트비트가 와야 연결된 것이다")
        log_event("UART_OPEN", f"{port} Node {name}")
        return lk
    except Exception as e:
        print(f"[UART] 열기 실패: {port} (Node {name}) | {e}")
        log_event("UART_OPEN_FAIL", f"{port} Node {name} {e}")
        return None


def direction(value):
    if value <= JOY_LOW:
        return "LOW"
    if value >= JOY_HIGH:
        return "HIGH"
    return "CENTER"


# ============================================================
# 11. 메인
# ============================================================
def main():
    global link_a, link_c, light_adc, last_y, bottom_since, bottom_triggered
    global sort_deadline, result_deadline

    print("\n===================================")
    print("       NODE B CONTROL SYSTEM")
    print("===================================\n")
    print(f"[LOG] {os.path.abspath(log_path)}")
    link_a = open_link(args.port_a, "A")
    link_c = open_link(args.port_c, "C", manual={P.REMOTE_TUNE})
    servo_start()
    servo_set_angle(0)
    change_state(IDLE, "(부팅)")
    print("[SYSTEM] 아래쪽 1초 유지 = START | 위쪽 = CHECK | 좌우 = MANUAL | 버튼 = E-STOP | 버튼 2초 유지 = RESET\n")

    t_start = time.monotonic()
    last_status_tx = 0.0
    last_print = 0.0
    led_percent = 0.0
    loops, worst_dt, prev_loop = 0, 0.0, t_start
    while True:
        now = time.monotonic()
        loops += 1
        worst_dt = max(worst_dt, now - prev_loop)
        prev_loop = now
        if loops % 500 == 0:
            log_event("LOOP", f"평균 {(now - t_start) / loops * 1000:.1f}ms, 최대 {worst_dt * 1000:.0f}ms")
        if args.run_seconds and now - t_start >= args.run_seconds:
            print(f"\n[SYSTEM] 지정한 시간이 지나 종료 (제어 루프 평균 {(now - t_start) / loops * 1000:.1f}ms, 최대 {worst_dt * 1000:.0f}ms)")
            return
        poll_button(now)

        # 1. ADC 입력
        joy_x = hw.read_adc(JOY_X_CH)
        joy_y = hw.read_adc(JOY_Y_CH)
        light_adc = hw.read_adc(LIGHT_CH)
        x_dir, y_dir = direction(joy_x), direction(joy_y)

        # 2. 조도 피드백 (확장1)
        led_percent = update_light(now, light_adc)

        # 3. UART 수신
        receive_all()

        # 4. STATUS 송신 (하트비트는 UartLink 가 1초마다 알아서 보낸다), 링크 감시
        if now - last_status_tx >= STATUS_PERIOD:
            for lk in (link_a, link_c):
                if lk is not None:
                    lk.send(P.STATUS, P.pack_status(P.STATE_IDS[state], angle, int(light_adc)))
            last_status_tx = now
        check_link()

        if state == WAIT_RESULT and result_deadline is not None and now >= result_deadline:
            result_deadline = None
            print("[FAULT] RESULT TIMEOUT")
            change_state(FAULT, "(RESULT 시간 초과)")
            servo_stop()

        # 5. 비상정지·FAULT 이면 아래 동작은 하지 않는다
        if state in (E_STOP, FAULT):
            time.sleep(LOOP_DT)
            continue

        # 6. START / STOP : 조이스틱 아래로 1초 유지
        if y_dir == "LOW":
            if bottom_since is None:
                bottom_since = now
            elif now - bottom_since >= 1.0 and not bottom_triggered:
                bottom_triggered = True
                if state == IDLE:
                    servo_start()
                    servo_set_angle(0)
                    change_state(READY, "(조이스틱 START)")
                elif state == READY:
                    servo_set_angle(0)
                    change_state(IDLE, "(조이스틱 STOP)")
        else:
            bottom_since = None
            bottom_triggered = False

        # 7. CHECK : 조이스틱을 위로 밀 때 한 번
        if y_dir == "HIGH" and last_y != "HIGH" and state == READY:
            request_classification("(조이스틱 CHECK)")

        # 8. MANUAL : 좌우로 게이트 직접 제어
        if state in (READY, MANUAL):
            if x_dir == "LOW":
                if state != MANUAL:
                    change_state(MANUAL, "(조이스틱 좌)")
                servo_set_angle(-SERVO_LIMIT)
            elif x_dir == "HIGH":
                if state != MANUAL:
                    change_state(MANUAL, "(조이스틱 우)")
                servo_set_angle(SERVO_LIMIT)
            elif state == MANUAL:
                servo_set_angle(0)
                change_state(READY, "(MANUAL 종료)")

        # 9. SORTING 끝나면 0° 로 복귀
        if state == SORTING and sort_deadline is not None and now >= sort_deadline:
            servo_set_angle(0)
            sort_deadline = None
            change_state(READY, "(분류 완료, 0° 복귀)")

        # 10. 상태 표시
        if not args.quiet and now - last_print >= 0.25:
            print(f"\rSTATE:{state:<11} X:{joy_x:5.0f} Y:{joy_y:5.0f} LIGHT:{light_adc:5.0f}/{light_normal} "
                  f"LED:{led_percent:4.0f}% ANGLE:{angle:+3d} ", end="", flush=True)
            last_print = now
        last_y = y_dir
        time.sleep(LOOP_DT)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[SYSTEM] 종료 요청")
    finally:
        print("[SYSTEM] 하드웨어 정리")
        for name, lk in (("A", link_a), ("C", link_c)):
            if lk is not None:
                print(f"[UART {name}] 통계 {lk.stats}")
                log_event("LINK_STATS", f"Node {name} {lk.stats}")
                lk.close()
        try:
            servo_stop()
            hw.close()
        except Exception:
            pass
        log_file.close()
        print("[SYSTEM] 종료 완료")
