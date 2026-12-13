"""
node_c_main.py — Node C (HMI): IMU 제스처 → Node B, 운영 통계·로그, 서보 보정, 결함 주입
==========================================================================
  python3 node_c_main.py                         # 진짜 (UART /dev/ttyAMA0, IMU + 제스처 모델)
  python3 node_c_main.py --no-imu --port socket://127.0.0.1:5002     # 컴퓨터 시험 (IMU 없이 메뉴로 제스처 송신)

제스처 → 동작 (팀 합의):
  circle → GESTURE(1) 을 B 에 보낸다 : B 가 IDLE → READY
  shake  → REMOTE_TUNE(0x21) 을 B 에 보낸다 (확장2). ACK 까지의 시간(RTT)을 재서 300ms 안이면 PASS
  tap    → 직전 분류(EVENT)를 '오분류'로 표시하고 CSV 에 남긴다 (AI-6). B 에도 GESTURE(3) 로 알린다
B 가 보내는 EVENT(0x07) 로 분류 통계를 세고, LED_BOOST(0x20) 로 확장1(조도 안정화) 회복 시간을 기록한다.

메뉴 입력은 숫자 또는 q, s, 'c <클래스>', 'w <초>' (아래 대시보드 참고)
"""
import argparse
import csv
import os
import queue
import random
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import config  # noqa: E402
import protocol as P  # noqa: E402
from uart_link import UartLink  # noqa: E402

ap = argparse.ArgumentParser(description="Node C HMI")
ap.add_argument("--port", default=config.UART_PORT, help="Node B 와 연결된 UART (L2). 시험은 socket://host:port")
ap.add_argument("--no-imu", action="store_true", help="IMU·제스처 인식을 쓰지 않는다 (메뉴로만 제스처 송신)")
ap.add_argument("--th", type=float, default=0.8, help="제스처 확률 임계값 (IMU-5)")
ap.add_argument("--need", type=int, default=5, help="같은 제스처가 연속으로 나와야 하는 횟수(다수결, IMU-5)")
ap.add_argument("--cooldown", type=float, default=1.5, help="한 번 보낸 뒤 쉬는 시간(초)")
ap.add_argument("--cal-axis", default="roll", choices=["roll", "pitch"], help="서보 보정 때 쓸 IMU 각도 축")
ap.add_argument("--log-dir", default=os.path.join(HERE, "..", "logs"))
ap.add_argument("--verbose", action="store_true")
args = ap.parse_args()

TUNE_LIM = {P.TUNE_LIGHT: (-6, 6), P.TUNE_SERVO_OFFSET: (-5, 5), P.TUNE_TAU: (-4, 5)}   # 누적 단계 범위 (A, B 의 한계와 같다)
TUNE_NAMES = {1: "조도 기준(B)", 2: "서보 오프셋(B)", 3: "AI 임계값 τ(A)"}
CLASS_LABEL = {0: "snack", 1: "can", 2: "box", P.CLASS_EMPTY: "EMPTY", P.CLASS_UNKNOWN: "UNKNOWN"}


class NodeC:
    def __init__(self):
        self.rng = random.Random(7)
        self.running = True
        os.makedirs(args.log_dir, exist_ok=True)
        self.log_path = os.path.join(args.log_dir, time.strftime("node_c_%Y%m%d_%H%M%S.csv"))
        self.log_file = open(self.log_path, "w", newline="", encoding="utf-8")
        self.log_writer = csv.writer(self.log_file)
        self.log_writer.writerow(["time", "event", "detail", "metric", "pass"])
        self.log_lock = threading.Lock()
        self.link = UartLink(args.port, name="C", verbose=args.verbose).start()
        print(f"[UART] 열림: {args.port} (Node B) — B 의 하트비트가 와야 연결된 것이다")

        self.total = 0
        self.class_counts = {}
        self.last_event = None                       # 가장 최근 EVENT
        self.last_tapped = None                      # 가장 최근에 오분류로 표시한 EVENT
        self.events = {}                             # ref_seq → EVENT 정보
        self.ext1 = [0, 0]                           # LED_BOOST(mode 1) 시험 [횟수, 통과]
        self.ext2 = [0, 0]                           # REMOTE_TUNE 시험 [횟수, 통과]
        self.tune_target = P.TUNE_TAU
        self.tune_pos = {t: 0 for t in TUNE_LIM}
        self.tune_dir = {t: 1 for t in TUNE_LIM}
        self.gq = queue.Queue()
        self.imu = None
        self.imu_busy = False
        self.hb_seen = False

    # ── 로그 ──
    def log(self, event, detail="", metric="", passed=""):
        with self.log_lock:
            self.log_writer.writerow([time.strftime("%H:%M:%S") + f".{int(time.time() * 1000) % 1000:03d}",
                                      event, detail, metric, passed])
            self.log_file.flush()

    # ── B 에서 온 메시지 ──
    def rx_loop(self):
        while self.running:
            if not self.hb_seen and self.link.peer_seen():
                self.hb_seen = True
                print("\n[UART] Node B 하트비트 수신 시작")
            msg = self.link.poll(timeout=0.2)
            if msg is None:
                continue
            try:
                self.handle(msg)
            except Exception as e:
                print(f"\n[UART] 메시지 처리 오류 type={msg['type']:#04x}: {e}")
                self.log("MSG_ERROR", f"type={msg['type']:#04x} {e}")

    def handle(self, msg):
        t, pl = msg["type"], msg["payload"]
        if t == P.EVENT:                              # 분류 결과 알림 (B → C)
            ref, cid, conf, lat = P.unpack_event(pl)
            self.total += 1
            self.class_counts[cid] = self.class_counts.get(cid, 0) + 1
            ev = {"ref_seq": ref, "class_id": cid, "conf": conf, "latency_ms": lat, "tapped": False, "truth": None}
            self.events[ref] = ev
            self.last_event = ev
            print(f"\n[EVENT] REQ seq={ref} → {CLASS_LABEL.get(cid, cid)} {conf}% | 지연 {lat}ms")
            self.log("EVENT", f"ref_seq={ref} class={CLASS_LABEL.get(cid, cid)} conf={conf}", lat)
        elif t == P.LED_BOOST:                        # 확장1: 조도 안정화 보고 (ACK 는 링크가 자동으로 보냈다)
            mode, duty, adc, rec = P.unpack_led_boost(pl)
            ok = ""
            if mode == P.LED_LOW_LIGHT:
                ok = rec <= 500
                self.ext1[0] += 1
                self.ext1[1] += int(ok)
            names = {0: "정상 복귀", 1: "저조도 보정", 2: "UNKNOWN 으로 기준 상향"}
            print(f"\n[확장1 LED_BOOST] {names.get(mode, mode)} | LED {duty}% | ADC {adc} | 회복 {rec}ms"
                  + (f" ({'PASS' if ok else 'FAIL'})" if ok != "" else ""))
            self.log("EXT1_LED_BOOST", f"mode={mode} duty={duty}% adc={adc}", rec, ok)
        elif t == P.STATUS:
            pass                                      # 링크가 last_status 에 저장해 둔다
        else:
            self.log("UNKNOWN_MSG", f"type={t:#04x} len={len(pl)}")

    # ── 제스처 처리 (IMU 스레드를 막지 않게 따로 돈다) ──
    def on_gesture(self, gid, prob):
        self.gq.put((gid, prob))

    def gesture_worker(self):
        while self.running:
            try:
                gid, prob = self.gq.get(timeout=0.2)
            except queue.Empty:
                continue
            name = P.GESTURE_NAMES.get(gid, str(gid))
            print(f"\n[제스처] {name} ({prob}%)")
            self.log("GESTURE", f"{name} prob={prob}")
            if gid == P.G_CIRCLE:
                r = self.link.send(P.GESTURE, P.pack_gesture(gid, prob), need_ack=True)
                print(f"[→B] circle {'ACK' if r['ok'] else 'ACK 실패'} ({r['ms']:.0f}ms, 시도 {r['tries']})")
                self.log("GESTURE_TX", "circle", f"{r['ms']:.0f}", r["ok"])
            elif gid == P.G_SHAKE:
                self.trigger_tune()
            elif gid == P.G_TAP:
                self.mark_misclassified()
                r = self.link.send(P.GESTURE, P.pack_gesture(gid, prob), need_ack=True)
                self.log("GESTURE_TX", "tap", f"{r['ms']:.0f}", r["ok"])

    def mark_misclassified(self):
        """tap: 직전 분류를 오분류로 표시. ref_seq 가 A 의 classify_*.csv 의 req_seq 와 같다 (AI-6)"""
        ev = self.last_event
        if ev is None:
            print("[TAP] 표시할 분류 결과가 아직 없다")
            self.log("TAP", "분류 결과 없음")
            return
        ev["tapped"] = True
        self.last_tapped = ev
        print(f"[TAP] REQ seq={ev['ref_seq']} ({CLASS_LABEL.get(ev['class_id'])}) 를 오분류로 표시. "
              "실제 클래스를 알면 메뉴에서 'c 0|1|2|e' 로 입력")
        self.log("TAP", f"ref_seq={ev['ref_seq']} predicted={CLASS_LABEL.get(ev['class_id'])}")

    def set_truth(self, token):
        ev = self.last_tapped
        if ev is None:
            print("먼저 tap 으로 오분류를 표시해야 한다")
            return
        cid = {"0": 0, "1": 1, "2": 2, "e": P.CLASS_EMPTY}.get(token)
        if cid is None:
            print("클래스는 0(snack) 1(can) 2(box) e(empty)")
            return
        ev["truth"] = cid
        print(f"[TAP] REQ seq={ev['ref_seq']} 의 실제 클래스 = {CLASS_LABEL[cid]}")
        self.log("TRUTH", f"ref_seq={ev['ref_seq']} true={CLASS_LABEL[cid]}")

    # ── 확장2: 원격 튜닝 ──
    def trigger_tune(self, target=None, delta=None):
        target = target or self.tune_target
        lo, hi = TUNE_LIM[target]
        if delta is None:                             # 끝에 닿으면 방향을 뒤집는다 (한쪽으로만 가다 갇히지 않게)
            if not lo <= self.tune_pos[target] + self.tune_dir[target] <= hi:
                self.tune_dir[target] = -self.tune_dir[target]
            delta = self.tune_dir[target]
        payload = P.pack_tune(target, delta)
        r = self.link.send(P.REMOTE_TUNE, payload, need_ack=True)         # t0 = 송신 직전, t1 = ACK 수신
        rtt = r["ms"]
        ok = r["ok"] and rtt <= 300.0
        self.ext2[0] += 1
        self.ext2[1] += int(ok)
        if r["ok"]:
            self.tune_pos[target] = max(lo, min(hi, self.tune_pos[target] + delta))
        info = f"target={target}({TUNE_NAMES[target]}) delta={delta:+d} tries={r['tries']}"
        print(f"[확장2 REMOTE_TUNE] {info} | RTT {rtt:.1f}ms {'PASS' if ok else 'FAIL'} (≤300ms)")
        self.log("EXT2_REMOTE_TUNE", info, f"{rtt:.1f}", ok)

    # ── 결함 주입 (COM-5) ──
    def corrupt(self, frame, kind):
        b = bytearray(frame)
        if kind == "bitflip":
            b[self.rng.randrange(len(b))] ^= 1 << self.rng.randrange(8)
        elif kind == "drop":
            del b[self.rng.randrange(len(b))]
        elif kind == "header":
            b[self.rng.randrange(2)] ^= 0xFF
        elif kind == "badsum":
            b[-1] = (b[-1] + 1) & 0xFF
        return bytes(b)

    def inject_one(self, kind):
        # 정상이었다면 서보를 +20° 로 보내는 SERVO_TEST. B 가 이걸 실행하면 '오동작'이다
        frame = P.build(P.SERVO_TEST, self.link._next_seq(), P.pack_servo_test(20))
        before = self.link.stats["nack_rx"]
        self.link.send_raw(self.corrupt(frame, kind))
        time.sleep(0.3)
        got = self.link.stats["nack_rx"] - before
        print(f"[결함주입] {kind}: B 가 NACK {got}번 (헤더·길이가 깨지면 NACK 없이 조용히 버린다)")
        self.log("FAULT_INJECT", kind, got)

    def mixed_test(self, n):
        """n 개 중 10% 를 손상해서 보낸다. 정상 패킷은 ACK 를 받아야 하고, 손상 패킷은 B 가 실행하면 안 된다"""
        kinds = ["bitflip", "drop", "header", "badsum"]
        ok_cnt = valid = bad = 0
        nack0 = self.link.stats["nack_rx"]
        for _ in range(n):
            if self.rng.random() < 0.10:
                bad += 1
                frame = P.build(P.SERVO_TEST, self.link._next_seq(), P.pack_servo_test(20))
                self.link.send_raw(self.corrupt(frame, self.rng.choice(kinds)))
                time.sleep(0.15)                       # 덜 온 프레임을 파서가 버릴 시간(50ms) 이상 기다린다
            else:
                valid += 1
                r = self.link.send(P.SERVO_TEST, P.pack_servo_test(0), need_ack=True)
                ok_cnt += int(r["ok"])
                time.sleep(0.02)
        nack = self.link.stats["nack_rx"] - nack0
        print(f"\n[결함주입 혼합 시험] 총 {n}개: 정상 {valid}개 중 ACK {ok_cnt}개, 손상 {bad}개 (B 의 NACK {nack}번)")
        print("  → Node B 의 logs/node_b_*.csv 에서 'SERVO_TEST,angle=20' 이 0줄이어야 한다 (손상 패킷을 실행하지 않았다는 증거)")
        self.log("FAULT_MIXED", f"total={n} valid={valid} acked={ok_cnt} damaged={bad} nack={nack}", "", ok_cnt == valid)

    # ── 서보 보정 ──
    def run_calibration(self):
        if self.imu is None:
            print("IMU 가 없어 서보 보정을 할 수 없다 (--no-imu 를 뺀다)")
            return
        import servo_cal
        from imu_sensor import Ticker
        self.imu_busy = True
        try:
            time.sleep(0.2)
            res = servo_cal.full_procedure(self.link, self.imu, Ticker(), args.cal_axis)
            self.log("SERVO_CAL", f"slope={res['slope_cal']:.3f} icpt={res['icpt_cal']:.1f} csv={os.path.basename(res['raw_csv'])}",
                     f"before={res['rmse_before']:.2f} after={res['rmse_after']:.2f}", res["pass"])
        except Exception as e:
            print(f"서보 보정 중단: {e}")
            self.log("SERVO_CAL_FAIL", str(e))
        finally:
            self.imu_busy = False

    # ── IMU 스레드 ──
    def imu_loop(self):
        from gesture_ml import MODEL_FILE, GestureDetector, GestureModel
        from imu_sensor import Ticker, sample_row
        if not os.path.isfile(MODEL_FILE):
            print("[IMU] 제스처 모델이 없다 — gesture_ml.py train 을 먼저 한다. 메뉴로만 제스처를 보낼 수 있다")
            return
        det = GestureDetector(GestureModel.load(), th=args.th, need=args.need, cooldown=args.cooldown)
        tk = Ticker()
        try:
            while self.running:
                dt = tk.wait()
                if self.imu_busy:
                    continue
                g = det.push(sample_row(self.imu.update(dt)))
                if g is not None:
                    self.on_gesture(*g)
        finally:
            print("\n" + tk.report())
            self.log("IMU_DT", tk.report())

    # ── 화면 ──
    def dashboard(self):
        st = self.link.last_status
        bst = {v: k for k, v in P.STATE_IDS.items()}.get(st[0], "?") if st else "미수신"
        hb = "연결됨(OK)" if self.link.peer_alive() else "미수신"
        print("\n" + "=" * 66)
        print(f" [Node C HMI] B 링크: {hb} | B 상태: {bst} | 로그: {os.path.basename(self.log_path)}")
        print(f" 누적 분류: {self.total}건 { {CLASS_LABEL.get(k, k): v for k, v in self.class_counts.items()} }")
        print(f" 확장1(조도 안정화) {self.ext1[1]}/{self.ext1[0]} PASS (≤500ms) | 확장2(원격 튜닝) {self.ext2[1]}/{self.ext2[0]} PASS (≤300ms)")
        print("-" * 66)
        print("  1: 제스처 수동 송신 (circle / shake / tap)")
        print("  2: 서보 보정 자동 실행 (IMU 필요, 약 2분)")
        print(f"  3: [확장2] 튜닝 대상 변경/송신 (지금 target={self.tune_target} {TUNE_NAMES[self.tune_target]})")
        print("  4: [결함주입] 손상 패킷 1개 (bitflip/drop/header/badsum)")
        print("  5: [결함주입] 범위 밖 서보 지령(250°) — B 가 거부하고 로그를 남겨야 한다")
        print("  6: [결함주입] 혼합 시험 (N 패킷 중 10% 손상)")
        print("  c <0|1|2|e>: 마지막 tap 의 실제 클래스 입력 | w <초>: 대기 | s: 새로고침 | q: 종료")
        print("=" * 66)

    def run(self):
        threading.Thread(target=self.rx_loop, daemon=True).start()
        threading.Thread(target=self.gesture_worker, daemon=True).start()
        if not args.no_imu:
            try:
                from imu_sensor import MPU6050
                self.imu = MPU6050()
                self.imu.calibrate_gyro(100)
                threading.Thread(target=self.imu_loop, daemon=True).start()
            except Exception as e:
                print(f"[IMU 알림] 센서 비활성화 ({e}) — 메뉴로만 제스처를 보낼 수 있다")
        self.dashboard()
        try:
            while self.running:
                try:
                    cmd = input("\n선택 > ").strip().lower()
                except EOFError:
                    time.sleep(1.0)                    # 파이프로 명령을 줄 때: 끝나기 전에 비동기 처리가 끝날 시간
                    break
                parts = cmd.split()
                if not parts:
                    continue
                if parts[0] == "1":
                    k = input("제스처 (c=circle, s=shake, t=tap): ").strip().lower() if len(parts) < 2 else parts[1]
                    gid = {"c": P.G_CIRCLE, "s": P.G_SHAKE, "t": P.G_TAP}.get(k[:1])
                    if gid is None:
                        print("c, s, t 중 하나")
                    else:
                        self.on_gesture(gid, 100)
                elif parts[0] == "2":
                    self.run_calibration()
                elif parts[0] == "3":
                    t = input("target (1=조도 2=서보오프셋 3=τ, 엔터=그대로): ").strip() if len(parts) < 2 else parts[1]
                    if t in ("1", "2", "3"):
                        self.tune_target = int(t)
                    self.trigger_tune()
                elif parts[0] == "4":
                    k = input("종류 (bitflip/drop/header/badsum): ").strip() if len(parts) < 2 else parts[1]
                    if k in ("bitflip", "drop", "header", "badsum"):
                        self.inject_one(k)
                elif parts[0] == "5":
                    r = self.link.send(P.SERVO_TEST, P.pack_servo_test(250), need_ack=True)
                    print(f"[결함주입] 범위 밖 서보 지령 250° → ACK {'OK' if r['ok'] else '실패'} (B 로그에 SERVO_REJECT 가 남아야 한다)")
                    self.log("FAULT_INJECT", "servo 250deg", "", r["ok"])
                elif parts[0] == "6":
                    n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 100
                    self.mixed_test(n)
                elif parts[0] == "c" and len(parts) > 1:
                    self.set_truth(parts[1])
                elif parts[0] == "w" and len(parts) > 1:
                    time.sleep(float(parts[1]))
                elif parts[0] == "s":
                    self.dashboard()
                elif parts[0] == "q":
                    break
        finally:
            self.running = False
            print(f"\n[종료] 통계 {self.link.stats}")
            self.log("LINK_STATS", str(self.link.stats))
            self.link.close()
            self.log_file.close()
            print(f"[종료] 로그 저장: {self.log_path}")


if __name__ == "__main__":
    NodeC().run()
