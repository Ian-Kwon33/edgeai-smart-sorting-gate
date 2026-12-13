"""
servo_cal_face.py — 센서를 서보 팔 앞면에 '세워서' 붙였을 때 쓰는 서보 보정 실행기
==============================================================================
붙이는 방향 : 칩 면이 앞(서보 축이 향하는 쪽), 보드의 Y 화살표가 위, X 화살표가 오른쪽
바뀌는 점   : 서보가 Z축으로 돌기 때문에 상보필터(roll, pitch) 대신 가속도 두 축으로 각도를 구한다
              각도 = atan2(-ax, ay)      (서보가 멈춘 뒤에 재므로 중력 방향만 보면 된다)
기존 파일(node_c_main.py, servo_cal.py)은 고치지 않는다. 제스처 인식은 끈 채로 실행한다.

실행 :  python3 node_c/servo_cal_face.py          → 메뉴에서 2
        python3 node_c/servo_cal_face.py --flip   → 1100us 에서 각도가 + 로 나올 때
"""
import math
import os
import runpy
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import servo_cal  # noqa: E402

SIGN = 1.0
if "--flip" in sys.argv:
    sys.argv.remove("--flip")
    SIGN = -1.0


def measure_angle(imu, ticker, axis, seconds=1.0):
    """seconds 동안 가속도로 구한 각도를 평균 (axis 는 쓰지 않는다)"""
    vals, t_end = [], time.monotonic() + seconds
    while time.monotonic() < t_end:
        d = imu.update(ticker.wait())
        vals.append(math.degrees(math.atan2(-d["ax"], d["ay"])))
    return SIGN * sum(vals) / len(vals)


servo_cal.measure_angle = measure_angle          # 보정 절차 안의 '각도 재기'만 바꾼다
sys.argv += ["--th", "1.01"]                     # 제스처가 나가지 않게
runpy.run_path(os.path.join(HERE, "node_c_main.py"), run_name="__main__")
