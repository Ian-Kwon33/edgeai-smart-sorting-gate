"""
main.py — Node A 메인: B 의 REQ_CLASSIFY 를 받으면 촬영 → 전처리 → 추론 → RESULT 를 보내고 ACK 를 기다린다
==========================================================================
  $ source ~/ai_lab_env/bin/activate
  $ cd ~/Embedded/PBL/node_a
  $ python3 main.py                              # 진짜 동작 (카메라 + INT8 모델, /dev/ttyAMA0)
  $ python3 main.py --fake-result can            # 가짜 A: 카메라·모델 없이 항상 can(1)로 답한다 (B 가 먼저 연결 시험할 때)
  $ python3 main.py --port socket://127.0.0.1:5555   # 같은 Pi 안의 가짜 B(tools/fake_node_b.py)와 시험

신뢰도(%) 가 --tau 보다 낮으면 class_id 를 0xFF(UNKNOWN) 로 보낸다. τ 는 AI-5 에서 그래프로 정할 때까지 임시값이다.
RESULT 의 infer_ms 는 "전처리 + 모델 추론" 시간이다 (촬영 시간은 로그에 따로 남는다).
분류할 때마다 ../logs/classify_*.csv 에 한 줄 기록한다 (AI-6: C 의 tap 로그와 SEQ 로 합쳐 혼동행렬).
  req_seq = B 가 보낸 REQ_CLASSIFY 의 SEQ. B 가 C 에게 보내는 EVENT 의 ref_seq 와 같은 값이라 이걸로 합친다.
확장2: B 가 중계한 REMOTE_TUNE(target=3) 을 받으면 τ 를 ±5%p (50~95%) 바꾸고 ../logs/tune_*.csv 에 기록한 뒤 ACK 한다.
"""
import argparse
import csv
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import protocol as P  # noqa: E402
from uart_link import UartLink  # noqa: E402

NAMES = ["snack", "can", "box", "empty"]
IDS = [0, 1, 2, P.CLASS_EMPTY]

ap = argparse.ArgumentParser(description="Node A 메인")
ap.add_argument("--port", default="/dev/ttyAMA0", help="UART 장치 또는 socket://host:port")
ap.add_argument("--model", default=os.path.join(HERE, "..", "models", "pre_node_a_int8.tflite"))
ap.add_argument("--tau", type=float, default=70.0, help="신뢰도(%%) 가 이보다 낮으면 UNKNOWN (임시값)")
ap.add_argument("--fake-result", default=None, help="가짜 A: snack/can/box/empty/unknown 중 하나로 항상 답한다")
ap.add_argument("--source", default=None, help="카메라: 생략(자동) | pi | usb | 이미지 파일")
ap.add_argument("--focus", default="0.9", help="렌즈 위치 (촬영 때와 같게)")
ap.add_argument("--light-warn", type=int, default=0, help="조도 ADC 값이 이보다 작으면 경고 (0 이면 끔)")
ap.add_argument("--max", type=int, default=0, help="이만큼 처리하면 끝낸다 (0 이면 계속)")
ap.add_argument("--log-dir", default=os.path.join(HERE, "..", "logs"))
ap.add_argument("--verbose", action="store_true", help="주고받는 패킷을 모두 출력")
a = ap.parse_args()

# ── 가짜 결과 설정 ──
fake = None
if a.fake_result is not None:
    key = a.fake_result.lower()
    fake = {"unknown": P.CLASS_UNKNOWN, "empty": P.CLASS_EMPTY}.get(key)
    if fake is None:
        fake = IDS[NAMES.index(key)] if key in NAMES else int(key, 0)
    print(f"[가짜 A] 카메라·모델 없이 항상 class_id={fake:#04x} 로 답한다")

# ── 카메라·모델 ──
clf = cam = None
if fake is None:
    from camera import Camera
    from cam_utils import set_focus
    from infer import Classifier
    clf = Classifier(a.model)
    cam = Camera(source=a.source)
    if cam.kind == "synthetic":
        sys.exit("카메라를 찾지 못했다 (rpicam-hello --list-cameras 로 확인)")
    t0 = time.time()
    while time.time() - t0 < 2.0:               # 노출 안정
        cam.read()
    set_focus(cam, a.focus)
    print(f"[A] 카메라 {cam.kind}, 모델 {os.path.basename(a.model)}, τ={a.tau:.0f}%")

# ── 로그 ──
os.makedirs(a.log_dir, exist_ok=True)
log_path = os.path.join(a.log_dir, time.strftime("classify_%Y%m%d_%H%M%S.csv"))
FIELDS = ["time", "req_seq", "result_seq", "tau", "trigger", "light_adc", "class_id", "class", "conf", "capture_ms", "pre_ms",
          "infer_ms", "total_ms", "acked", "tries"]
logf = open(log_path, "w", newline="", encoding="utf-8")
logw = csv.DictWriter(logf, fieldnames=FIELDS)
logw.writeheader()

# 확장2: B 가 중계한 REMOTE_TUNE 은 τ 를 실제로 바꾼 '뒤에' ACK 한다 (manual_ack) → C 가 받은 ACK = 반영 완료
link = UartLink(a.port, name="A", verbose=a.verbose, manual_ack={P.REMOTE_TUNE}).start()
print(f"[A] 링크 {a.port} 시작. 로그 → {os.path.abspath(log_path)}")
print("[A] B 의 REQ_CLASSIFY 를 기다린다 (끝내려면 Ctrl+C)")

tune_path = os.path.join(a.log_dir, time.strftime("tune_%Y%m%d_%H%M%S.csv"))
tunef = open(tune_path, "w", newline="", encoding="utf-8")
tunew = csv.writer(tunef)
tunew.writerow(["time", "seq", "target", "delta", "tau_before", "tau_after", "result"])

tau = float(a.tau)                             # 지금 쓰는 τ (REMOTE_TUNE 으로 바뀔 수 있다)


def handle_tune(msg):
    """REMOTE_TUNE 처리: target 3(τ) 만 A 의 몫. τ 는 50~95%, 한 번에 5%p, 범위를 벗어나면 끝값에 멈춘다"""
    global tau
    target, delta = P.unpack_tune(msg["payload"])
    before = tau
    if target == P.TUNE_TAU:
        tau = float(min(P.TAU_MAX, max(P.TAU_MIN, tau + P.TAU_STEP * delta)))
        link.ack(msg["seq"])                   # 반영한 뒤에 ACK
        result = "ok" if tau != before else "limit"
        print(f"[A] 원격 튜닝: τ {before:.0f}% → {tau:.0f}% (delta {delta:+d}, {result})")
    else:
        link.nack(msg["seq"])                  # A 가 처리할 수 있는 target 이 아니다
        result = "bad_target"
        print(f"[A] 원격 튜닝 target={target} 은 A 의 몫이 아니다 → NACK")
    tunew.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), msg["seq"], target, delta, before, tau, result])
    tunef.flush()


done = 0
last_alive = None
try:
    while a.max == 0 or done < a.max:
        alive = link.peer_alive()
        if alive != last_alive:
            print("[A] B 하트비트", "정상" if alive else "없음 (3초 이상)")
            last_alive = alive
        if link.closed:
            sys.exit("[A] 링크가 끊겼다")
        msg = link.poll(timeout=0.5)
        if msg is not None and msg["type"] == P.REMOTE_TUNE:
            handle_tune(msg)
            continue
        if msg is None or msg["type"] != P.REQ_CLASSIFY:
            continue
        if len(msg["payload"]) < 3:            # 길이가 모자란 REQ 는 무시 (프로그램이 죽지 않게)
            print(f"[A] 잘못된 REQ (payload {len(msg['payload'])}바이트) 무시")
            continue
        t_req = time.perf_counter()
        trigger, light = P.unpack_req(msg["payload"])
        if a.light_warn and light < a.light_warn:
            print(f"[A] 경고: 조도 {light} < {a.light_warn} (어두움) — 분류는 계속한다")
        cap_ms = pre_ms = 0.0
        if fake is not None:
            class_id, conf, infer_ms, name = fake, 99, 1, "fake"
        else:
            t0 = time.perf_counter()
            frame = cam.read()
            cap_ms = (time.perf_counter() - t0) * 1000
            r = clf.classify(frame)
            conf = int(round(r["conf"] * 100))
            pre_ms = r["pre_ms"]
            infer_ms = int(round(r["pre_ms"] + r["infer_ms"]))
            name = r["name"]
            class_id = P.CLASS_UNKNOWN if conf < tau else IDS[r["index"]]
        sent = link.send(P.RESULT, P.pack_result(class_id, conf, infer_ms), need_ack=True)
        total_ms = (time.perf_counter() - t_req) * 1000
        done += 1
        label = {P.CLASS_UNKNOWN: "UNKNOWN", P.CLASS_EMPTY: "EMPTY"}.get(class_id, str(class_id))
        print(f"[A] #{done:3d} REQ seq={msg['seq']:3d} trigger={trigger} 조도={light} → {name} {conf}% → class_id={label} "
              f"| 촬영 {cap_ms:.0f} + 처리 {infer_ms} ms, 전체 {total_ms:.0f} ms | ACK {'OK' if sent['ok'] else '실패'} (시도 {sent['tries']})")
        logw.writerow({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "req_seq": msg["seq"], "result_seq": sent["seq"],
                       "tau": tau, "trigger": trigger,
                       "light_adc": light, "class_id": class_id, "class": name, "conf": conf,
                       "capture_ms": round(cap_ms, 1), "pre_ms": round(pre_ms, 1), "infer_ms": infer_ms,
                       "total_ms": round(total_ms, 1), "acked": int(sent["ok"]), "tries": sent["tries"]})
        logf.flush()
except KeyboardInterrupt:
    print("\n[A] 종료")
finally:
    print("[A] 통계", link.stats)
    link.close()
    logf.close()
    tunef.close()
    if cam is not None:
        cam.close()
