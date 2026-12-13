"""
servo_cal.py — IMU 로 서보 각도를 재서 보정계수를 만든다 (ACT-4, IMU-6)
==========================================================================
절차 (Node C 메뉴 2 번이 자동으로 한다):
  1. IMU 를 게이트 팔에 고정한다. C 가 CAL_SET 으로 펄스 1100~1900us (9점) 를 3번씩 B 에 지령한다
  2. 서보가 멈춘 뒤 1초 기다렸다가 1초 동안 IMU 각도를 평균 → (펄스, 각도) 27개 → data/servo_cal_raw_*.csv
  3. 선형회귀  각도 = a·펄스 + b  를 두 방법으로 구하고 비교한다
       - 정규방정식(해석해, np.polyfit 과 같은 답)   - 경사하강법(직접 구현, 입력을 표준화해서 수렴시킨다)
  4. 보정계수 : 게이트 각도 d(°) 를 내는 펄스 = (1/a)·d + 1500   → CAL_COEF(slope=1/a, intercept=1500) 를 B 에 보낸다
     (각도는 '1500us 일 때의 IMU 각도'를 0° 로 잡은 상대 각도다)
  5. 검증 : 학습에 쓰지 않은 각도 5점(-30,-15,0,15,30)을 SERVO_TEST 로 지령하고, 보정 전(기본 10us/°)과 보정 후의
     RMSE 를 비교한다 (목표 ≤ 3°)

오프라인 다시 계산:  python3 servo_cal.py fit data/servo_cal_raw_XXXX.csv
"""
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "common"))
import protocol as P  # noqa: E402

PULSES = list(range(1100, 1901, 100))           # 9점
REPEATS = 3
VALID_ANGLES = (-30, -15, 0, 15, 30)             # 검증 각도 5점 (학습에는 안 쓴다)
DEFAULT_SLOPE, DEFAULT_ICPT = 10.0, 1500.0       # 보정 전 B 의 기본 변환 (10us/°)


def rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def fit_normal_equation(x, y):
    """해석해: a = Σ(x-x̄)(y-ȳ) / Σ(x-x̄)², b = ȳ - a·x̄"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    a = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    return float(a), float(y.mean() - a * x.mean())


def fit_gradient_descent(x, y, lr=0.1, epochs=2000):
    """경사하강법 직접 구현. x 를 (x-평균)/표준편차 로 바꿔서 학습한 뒤 원래 단위로 되돌린다
    (펄스가 1000~2000 이라 그대로 하면 학습률을 못 정해서 수렴하지 않는다)"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    mx, sx = x.mean(), x.std()
    z = (x - mx) / sx
    w = b = 0.0
    n = len(z)
    for _ in range(epochs):
        err = w * z + b - y
        w -= lr * (2.0 / n) * np.sum(err * z)
        b -= lr * (2.0 / n) * np.sum(err)
    a = w / sx
    return float(a), float(b - a * mx)


def analyze(rows):
    """rows: [(pulse, angle)] → 결과 dict. 9점×3번 측정값으로 회귀하고 계수를 만든다"""
    p = np.array([r[0] for r in rows], float)
    th = np.array([r[1] for r in rows], float)
    a_n, b_n = fit_normal_equation(p, th)
    a_g, b_g = fit_gradient_descent(p, th)
    a_np, b_np = np.polyfit(p, th, 1)
    res = {"a_normal": a_n, "b_normal": b_n, "a_gd": a_g, "b_gd": b_g, "a_polyfit": float(a_np), "b_polyfit": float(b_np),
           "fit_rmse": rmse(th, a_n * p + b_n), "slope_cal": 1.0 / a_n, "icpt_cal": 1500.0}
    return res


def print_analysis(res):
    print("================ 서보 보정 회귀 결과 (보고서용) ================")
    print(f"해석해(정규방정식) : 각도 = {res['a_normal']:.5f}·펄스 + ({res['b_normal']:.3f})")
    print(f"np.polyfit         : 각도 = {res['a_polyfit']:.5f}·펄스 + ({res['b_polyfit']:.3f})")
    print(f"경사하강법         : 각도 = {res['a_gd']:.5f}·펄스 + ({res['b_gd']:.3f})")
    print(f"회귀 잔차 RMSE(학습점) : {res['fit_rmse']:.3f}°")
    print(f"보정계수 : 펄스 = {res['slope_cal']:.3f}·각도 + {res['icpt_cal']:.1f}   (이론값 기울기 약 11.1us/°, 기본 10us/°)")
    print("=================================================================")


def measure_angle(imu, ticker, axis, seconds=1.0):
    """seconds 동안 IMU 각도(axis) 를 평균"""
    vals, t_end = [], time.monotonic() + seconds
    while time.monotonic() < t_end:
        d = imu.update(ticker.wait())
        vals.append(d[axis])
    return -float(np.mean(vals))          # 센서를 붙인 방향이 반대라 부호를 뒤집는다 (펄스가 커지면 각도 +)


def settle(imu, ticker, seconds=1.0):
    """서보가 움직이는 동안은 읽기만 하고 버린다 (상보필터가 따라오도록)"""
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        imu.update(ticker.wait())


def run_measurement(link, imu, ticker, axis="roll", log=print, out_dir=os.path.join(HERE, "data")):
    """1100~1900us 를 9점×3번 지령하고 각도를 잰다. 돌려주는 값: [(pulse, angle)], 저장 경로"""
    rows = []
    order = PULSES * REPEATS
    for i, pulse in enumerate(order):
        r = link.send(P.CAL_SET, P.pack_cal_set(pulse), need_ack=True)
        if not r["ok"]:
            raise RuntimeError(f"CAL_SET {pulse}us 에 B 가 ACK 하지 않았다")
        settle(imu, ticker, 1.0)
        ang = measure_angle(imu, ticker, axis, 1.0)
        rows.append((pulse, ang))
        log(f"  [{i + 1:2d}/{len(order)}] 펄스 {pulse}us → 각도 {ang:+.2f}°")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, time.strftime("servo_cal_raw_%Y%m%d_%H%M%S.csv"))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pulse_us", "angle_deg"])
        w.writerows(rows)
    return rows, path


def run_validation(link, imu, ticker, slope, icpt, axis="roll", log=print):
    """계수를 B 에 보내고 5개 각도를 지령해서 실제 각도(상대)와 비교. 돌려주는 값: RMSE, [(지령, 측정)]"""
    r = link.send(P.CAL_COEF, P.pack_cal_coef(slope, icpt), need_ack=True)
    if not r["ok"]:
        raise RuntimeError("CAL_COEF 에 B 가 ACK 하지 않았다")
    link.send(P.SERVO_TEST, P.pack_servo_test(0), need_ack=True)
    settle(imu, ticker, 1.0)
    ref = measure_angle(imu, ticker, axis, 1.0)                  # 0° 지령 때의 각도 = 기준
    pairs = []
    for ang in VALID_ANGLES:
        link.send(P.SERVO_TEST, P.pack_servo_test(ang), need_ack=True)
        settle(imu, ticker, 1.0)
        meas = measure_angle(imu, ticker, axis, 1.0) - ref
        pairs.append((ang, meas))
        log(f"  지령 {ang:+d}° → 측정 {meas:+.2f}°")
    return rmse([p[0] for p in pairs], [p[1] for p in pairs]), pairs


def full_procedure(link, imu, ticker, axis="roll", log=print):
    """측정 → 회귀 → 검증(보정 전) → 계수 전송 → 검증(보정 후). 결과 dict 를 돌려준다"""
    log("[1/4] 9점 × 3번 측정 (약 1분)")
    rows, path = run_measurement(link, imu, ticker, axis, log)
    res = analyze(rows)
    print_analysis(res)
    log("[2/4] 검증(보정 전, 기본 10us/°)")
    before, pairs_b = run_validation(link, imu, ticker, DEFAULT_SLOPE, DEFAULT_ICPT, axis, log)
    log("[3/4] 보정계수를 B 에 보내고 검증(보정 후)")
    after, pairs_a = run_validation(link, imu, ticker, res["slope_cal"], res["icpt_cal"], axis, log)
    ok = after <= 3.0
    print(f"\n보정 전 RMSE {before:.2f}° → 보정 후 RMSE {after:.2f}°  ({'PASS' if ok else 'FAIL'}, 목표 ≤ 3°)")
    res.update({"rmse_before": before, "rmse_after": after, "raw_csv": path, "pass": ok})
    return res


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "fit":
        with open(sys.argv[2], encoding="utf-8") as f:
            r = csv.reader(f)
            next(r)
            data = [(float(a), float(b)) for a, b in r]
        print_analysis(analyze(data))
    else:
        print(__doc__)
