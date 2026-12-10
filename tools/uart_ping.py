"""
uart_ping.py — UART 선이 이어졌는지 확인하는 아주 작은 도구 (양쪽 Pi 어디서나 실행)
==========================================================================
하트비트(0x0E) 프레임을 1초마다 보내고, 들어오는 바이트를 16진수로 그대로 출력한다.
상대에서 같은 도구(또는 프로그램)를 돌리면 "받음: aa 55 04 0e ..." 가 1초마다 보여야 한다.
다른 프로그램이 같은 포트를 쓰고 있으면 먼저 끈다.

  $ python3 uart_ping.py /dev/ttyAMA0
"""
import sys
import time

import serial

port = sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyAMA0"
s = serial.Serial(port, 115200, timeout=0.1)


def frame(t, seq, payload=b""):
    body = bytes([2 + len(payload), t, seq]) + payload
    return b"\xAA\x55" + body + bytes([sum(body) & 0xFF])


seq, last = 0, 0
print(port, "열림. 끝내려면 Ctrl+C")
while True:
    if time.time() - last >= 1.0:
        s.write(frame(0x0E, seq, bytes([0, seq])))          # 하트비트 1개 보내기
        seq = (seq + 1) & 0xFF
        last = time.time()
        print("보냄: 하트비트")
    d = s.read(64)
    if d:
        print("받음:", d.hex(" "))
