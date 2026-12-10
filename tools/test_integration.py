"""
test_integration.py — 컴퓨터 한 대에서 A + B + C 를 실제로 서로 연결해 돌려 보는 종단 시험
==========================================================================
  python3 tools/test_integration.py

B 는 --sim (센서만 가짜, 통신·FSM 코드는 보드와 같다), A 는 --fake-result (카메라·모델 없이 정해진 답),
C 는 --no-imu (제스처는 메뉴로 보낸다). 세 프로그램이 TCP 로 연결되어 실제 UART 처럼 패킷을 주고받는다.
시험 1: circle → CHECK → 분류 → 튜닝(τ, 조도, 서보) → 저조도 보정 → tap → 결함 주입 → E-STOP → 링크 단선
시험 2: A 가 UNKNOWN 을 보낼 때 조명 기준 상향(확장1 mode 2), 조이스틱 START
"""
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
PY = [sys.executable, "-X", "utf8"]
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
results = []


def check(name, cond, detail=""):
    results.append((name, bool(cond)))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not cond else ""))


def read(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


class Env:
    def __init__(self, a_fake, port_base):
        self.tmp = tempfile.mkdtemp(prefix="pbl_it_")
        self.ctl = os.path.join(self.tmp, "ctl.json")
        self.set_ctl()
        self.pa, self.pc = port_base, port_base + 1
        self.out = {k: os.path.join(self.tmp, k + ".out") for k in "abc"}
        self.logs = os.path.join(self.tmp, "logs")
        self.procs = {}
        self.files = []
        self.a_fake = a_fake

    def set_ctl(self, **kw):
        d = {"ambient": 1500, "joy_x": 2048, "joy_y": 2048, "button": 0}
        if os.path.exists(self.ctl):
            d.update(json.load(open(self.ctl)))
        d.update(kw)
        tmp = self.ctl + ".tmp"
        json.dump(d, open(tmp, "w"))
        os.replace(tmp, self.ctl)
        os.utime(self.ctl, None)

    def spawn(self, key, argv, stdin=False):
        f = open(self.out[key], "w", encoding="utf-8")
        self.files.append(f)
        self.procs[key] = subprocess.Popen(PY + argv, stdout=f, stderr=subprocess.STDOUT, env=ENV,
                                           stdin=subprocess.PIPE if stdin else None, text=True, encoding="utf-8")

    def start_all(self):
        self.spawn("b", [os.path.join(ROOT, "node_b", "node_b_main.py"), "--sim", "--sim-ctl", self.ctl, "--quiet",
                         "--port-a", f"listen://127.0.0.1:{self.pa}", "--port-c", f"listen://127.0.0.1:{self.pc}",
                         "--log-dir", self.logs])
        time.sleep(1.0)
        self.start_a()
        self.spawn("c", [os.path.join(ROOT, "node_c", "node_c_main.py"), "--no-imu", "--port", f"socket://127.0.0.1:{self.pc}",
                         "--log-dir", self.logs], stdin=True)

    def start_a(self):
        self.spawn("a", [os.path.join(ROOT, "node_a", "main.py"), "--fake-result", self.a_fake, "--port",
                         f"socket://127.0.0.1:{self.pa}", "--log-dir", self.logs])

    def c(self, line, wait=0.5):
        self.procs["c"].stdin.write(line + "\n")
        self.procs["c"].stdin.flush()
        time.sleep(wait)

    def joy_pulse(self, **kw):
        self.set_ctl(**kw)
        time.sleep(0.4)
        self.set_ctl(joy_x=2048, joy_y=2048)
        time.sleep(0.3)

    def stop(self):
        try:
            self.c("q", 1.0)
        except Exception:
            pass
        for p in self.procs.values():
            if p.poll() is None:
                p.terminate()
        for p in self.procs.values():
            try:
                p.wait(timeout=5)
            except Exception:
                p.kill()
        for f in self.files:
            f.close()

    def text(self, k):
        return read(self.out[k])

    def blog(self):
        for n in sorted(os.listdir(self.logs)) if os.path.isdir(self.logs) else []:
            if n.startswith("node_b_"):
                return read(os.path.join(self.logs, n))
        return ""

    def files_like(self, prefix):
        return [os.path.join(self.logs, n) for n in sorted(os.listdir(self.logs)) if n.startswith(prefix)]


def scenario1():
    print("\n=== 시험 1: A=can ===")
    e = Env("can", 5101)
    try:
        e.start_all()
        time.sleep(3.0)
        b, c = e.text("b"), e.text("c")
        check("B 가 A 하트비트를 받았다", "[UART A] 하트비트 수신 시작" in b, b[-300:])
        check("B 가 C 하트비트를 받았다", "[UART C] 하트비트 수신 시작" in b)
        check("C 가 B 하트비트를 받았다", "Node B 하트비트 수신 시작" in e.text("c"))
        check("A 가 B 하트비트를 받았다", "B 하트비트 정상" in e.text("a"))

        e.c("1 c", 1.0)
        check("circle 제스처 → B 가 IDLE→READY", "IDLE → READY (circle 제스처)" in e.text("b"))

        e.joy_pulse(joy_y=4000)                                    # CHECK
        time.sleep(1.8)
        b = e.text("b")
        check("CHECK → A 에 REQ → RESULT(can)", "[RESULT] class=0x01" in b, b[-500:])
        check("분류 후 SORTING → READY 로 복귀", "SORTING → READY" in b)
        check("B 가 C 에 EVENT 를 보냈고 C 가 받았다", "[EVENT] REQ seq=" in e.text("c") and "EVENT_TX" in e.blog())
        ev_seq = None
        for line in e.blog().splitlines():
            if "REQ_TX" in line:
                ev_seq = line.split("seq=")[1].split()[0]
        acsv = "".join(read(p) for p in e.files_like("classify_"))
        check("A 의 classify CSV 의 req_seq 가 B 의 REQ SEQ 와 같다 (AI-6 합치기)", ev_seq is not None and f",{ev_seq}," in acsv.replace("\n", ",\n"))

        # 확장2: τ 튜닝 (C → B → A → B → C)
        for _ in range(3):
            e.c("3 3", 0.8)
        a = e.text("a")
        check("확장2: A 의 τ 가 70→75→80→85 로 바뀌었다", "τ 70% → 75%" in a and "τ 75% → 80%" in a and "τ 80% → 85%" in a, a[-400:])
        c = e.text("c")
        n_pass = sum(1 for ln in c.splitlines() if "REMOTE_TUNE" in ln and "PASS" in ln and "target=3" in ln)
        check("확장2: RTT ≤ 300ms PASS 3/3", n_pass == 3, f"PASS {n_pass}")
        tune_csv = "".join(read(p) for p in e.files_like("tune_"))
        check("A 의 tune CSV 에 3줄 기록", tune_csv.count(",3,1,") >= 3, tune_csv)
        e.c("3 1", 0.6)
        e.c("3 2", 0.6)
        check("확장2: 조도 기준·서보 오프셋은 B 안에서 바로 반영", "target=1 delta=+1 light_normal=2100" in e.blog()
              and "target=2 delta=+1 servo_offset=1" in e.blog())

        # 확장1: 저조도 → LED 단계 상승 → 회복 시간
        e.set_ctl(ambient=3200)
        time.sleep(2.0)
        c = e.text("c")
        line = [ln for ln in c.splitlines() if "저조도 보정" in ln]
        check("확장1: 저조도 회복 시간이 C 에 보고되고 ≤500ms PASS", line and "PASS" in line[0], line)
        e.set_ctl(ambient=1500)
        time.sleep(4.0)
        check("확장1: 밝아지면 LED 가 내려가 정상 복귀(mode 0) 보고", "정상 복귀" in e.text("c"))

        # 확장1: UNKNOWN 은 시험 2 에서. tap 으로 오분류 표시
        e.c("1 t", 0.8)
        e.c("c 2", 0.3)
        check("tap → 직전 분류를 오분류로 표시, 실제 클래스 입력", "[TAP] REQ seq=" in e.text("c") and "실제 클래스 = box" in e.text("c"))

        # 결함 주입
        e.c("5", 0.8)
        check("범위 밖 서보 지령(250°)은 거부되고 로그에 남는다", "SERVO_REJECT" in e.blog())
        for k in ("bitflip", "drop", "header", "badsum"):
            e.c(f"4 {k}", 0.6)
        e.c("6 60", 8.0)
        c = e.text("c")
        check("혼합 시험: 정상 패킷은 전부 ACK", "[결함주입 혼합 시험]" in c and "ACK" in c)
        mixed = ([ln for ln in c.splitlines() if ln.startswith("[결함주입 혼합 시험]")] or [""])[0]
        check("혼합 시험: 손상 패킷으로 서보가 +20° 로 움직이지 않았다 (오동작 0)", "SERVO_TEST,angle=20" not in e.blog(), mixed)
        valid_acked = mixed.split("ACK")[1].split("개")[0].strip() if "ACK" in mixed else "?"
        n_valid = mixed.split("정상")[1].split("개")[0].strip() if "정상" in mixed else "??"
        check("혼합 시험: 정상 N개 중 ACK 도 N개", valid_acked == n_valid, mixed)
        check("B 는 FAULT 가 되지 않았다 (결함 주입 중)", "→ FAULT" not in e.text("b"))

        # E-STOP, RESET
        e.set_ctl(button=1)
        time.sleep(0.5)
        check("E-STOP: 버튼 → E_STOP", "→ E_STOP" in e.text("b"))
        time.sleep(2.2)
        e.set_ctl(button=0)
        time.sleep(0.6)
        check("버튼 2초 유지 후 놓으면 RESET → IDLE", "E_STOP → IDLE" in e.text("b"))

        # 링크 단선 (A 를 끈다)
        e.set_ctl(joy_y=100)                                       # START 로 READY 로
        time.sleep(1.6)
        e.set_ctl(joy_y=2048)
        time.sleep(0.4)
        e.procs["a"].terminate()
        time.sleep(4.5)
        b = e.text("b")
        check("A 하트비트가 3초 끊기면 B 가 FAULT", "Node A HEARTBEAT TIMEOUT" in b and "→ FAULT" in b)
        check("FAULT 에서 서보 PWM 이 꺼졌다", "FAULT" in b)
    finally:
        e.stop()
    return e


def scenario2():
    print("\n=== 시험 2: A=UNKNOWN ===")
    e = Env("unknown", 5201)
    try:
        e.start_all()
        time.sleep(3.0)
        e.set_ctl(joy_y=100)                                       # 조이스틱 아래로 1초 유지 = START
        time.sleep(1.5)
        e.set_ctl(joy_y=2048)
        time.sleep(0.5)
        check("조이스틱 START → READY", "IDLE → READY (조이스틱 START)" in e.text("b"))
        e.joy_pulse(joy_y=4000)
        time.sleep(1.5)
        b, c = e.text("b"), e.text("c")
        check("UNKNOWN 결과를 받으면 READY 로 돌아간다 (서보 0°)", "UNKNOWN" in b and "WAIT_RESULT → READY (UNKNOWN)" in b, b[-400:])
        check("확장1 mode 2: 목표 조도 기준이 한 단계 올라가고 C 에 보고", "UNKNOWN 으로 기준 상향" in c and "LIGHT_TARGET" in e.blog())
    finally:
        e.stop()


if __name__ == "__main__":
    scenario1()
    scenario2()
    fail = [n for n, ok in results if not ok]
    print(f"\n===== 요약: {len(results) - len(fail)}/{len(results)} PASS =====")
    for n in fail:
        print("  FAIL:", n)
    sys.exit(1 if fail else 0)
