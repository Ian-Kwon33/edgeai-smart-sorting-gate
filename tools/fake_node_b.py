"""
fake_node_b.py — 가짜 Node B: A 에게 REQ_CLASSIFY 를 보내고 RESULT 를 받아 ACK 를 돌려주는 시험 도구
==========================================================================
B 가 아직 없을 때 A 의 통신·추론이 맞게 동작하는지 확인한다.

  한 Pi 안에서 (TCP):
    터미널 1 :  python3 fake_node_b.py --tcp 5555 --count 10
    터미널 2 :  python3 ../node_a/main.py --port socket://127.0.0.1:5555 --max 10
  진짜 UART 로 (다른 Pi 에 이 도구를 돌릴 때):  python3 fake_node_b.py --port /dev/ttyAMA0 --count 10

  --corrupt 20   : REQ 의 20% 는 체크섬이 틀리게 보낸다 (A 가 NACK 을 보내는지, 오동작이 없는지 확인)
  --ack-drop 30  : RESULT 에 대한 ACK 의 30% 는 일부러 안 보낸다 (A 가 다시 보내는지, 같은 SEQ 를 한 번만 처리하는지)
"""
import argparse
import os
import random
import socket
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
sys.path.insert(0, os.path.join(HERE, "..", "node_a"))
import protocol as P  # noqa: E402
from uart_link import SocketIO, UartLink  # noqa: E402

ap = argparse.ArgumentParser(description="가짜 Node B")
ap.add_argument("--tcp", type=int, default=0, help="이 포트로 서버를 열고 A 가 접속하길 기다린다")
ap.add_argument("--port", default="/dev/ttyAMA0")
ap.add_argument("--count", type=int, default=10)
ap.add_argument("--interval", type=float, default=1.0, help="REQ 를 보내는 간격(초)")
ap.add_argument("--trigger", type=int, default=0)
ap.add_argument("--light", type=int, default=2000)
ap.add_argument("--corrupt", type=int, default=0, help="REQ 중 체크섬을 깨뜨릴 비율(%)")
ap.add_argument("--ack-drop", type=int, default=0, help="RESULT 의 ACK 를 일부러 안 보낼 비율(%)")
ap.add_argument("--verbose", action="store_true")
a = ap.parse_args()
random.seed(1)

if a.tcp:
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.tcp))
    srv.listen(1)
    print(f"[가짜 B] 포트 {a.tcp} 에서 A 를 기다린다...")
    conn, _ = srv.accept()
    time.sleep(0.5)          # Windows 의 pyserial socket:// 는 접속 직후 도착한 첫 바이트를 버리므로 잠깐 기다린다
    link = UartLink(io=SocketIO(conn), name="fakeB", verbose=a.verbose)
else:
    link = UartLink(a.port, name="fakeB", verbose=a.verbose)

# ACK 를 일부러 빼먹는 기능: RESULT 에 대한 자동 ACK 를 가로챈다
if a.ack_drop:
    real_write = link._write
    def lossy_write(frame):
        is_ack = len(frame) > 4 and frame[3] == P.ACK                # 프레임: AA 55 LEN TYPE SEQ ...
        if is_ack and random.randrange(100) < a.ack_drop:
            print("[가짜 B] (ACK 를 일부러 보내지 않음)")
            return
        real_write(frame)
    link._write = lossy_write
link.start()
print("[가짜 B] 연결됨. REQ_CLASSIFY 를 보낸다")

lat, got, classes = [], 0, {}
for n in range(a.count):
    seq = link._next_seq()
    frame = bytearray(P.build(P.REQ_CLASSIFY, seq, P.pack_req(a.trigger, a.light)))
    if a.corrupt and random.randrange(100) < a.corrupt:
        bad = bytearray(frame)
        bad[-1] ^= 0xFF                                          # 체크섬 깨뜨리기
        link._write(bytes(bad))
        print(f"[가짜 B] #{n + 1} 일부러 깨진 REQ 전송 (seq={seq}) → A 가 NACK 을 보내야 한다")
        time.sleep(0.2)
    t0 = time.perf_counter()
    link._write(bytes(frame))
    deadline = time.time() + 5.0
    res = None
    while time.time() < deadline:
        m = link.poll(timeout=0.1)
        if m and m["type"] == P.RESULT:
            res = m
            break
    if res is None:
        print(f"[가짜 B] #{n + 1} RESULT 를 5초 안에 못 받았다")
    else:
        ms = (time.perf_counter() - t0) * 1000
        cid, conf, infer_ms = P.unpack_result(res["payload"])
        lat.append(ms)
        got += 1
        classes[cid] = classes.get(cid, 0) + 1
        print(f"[가짜 B] #{n + 1} RESULT class_id={cid:#04x} conf={conf}% infer_ms={infer_ms} | 왕복 {ms:.0f} ms")
    time.sleep(a.interval)

print("\n===== 요약 =====")
print(f"REQ {a.count}개 중 RESULT 수신 {got}개, class_id 분포 {{{', '.join(f'{k:#04x}: {v}' for k, v in sorted(classes.items()))}}}")
if lat:
    print(f"REQ→RESULT 시간: 중앙값 {statistics.median(lat):.0f} ms, 최대 {max(lat):.0f} ms")
print(f"A 의 하트비트 수신: {'정상' if link.peer_alive() else '없음'} (A 가동 {link.peer_uptime} 초)")
print("통계", link.stats)
link.close()
