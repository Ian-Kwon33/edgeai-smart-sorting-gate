"""
imu_sensor.py — MPU-6050(GY-521) 드라이버 (IMU-1, IMU-2, IMU-6)
==========================================================================
  imu = MPU6050()                # WHO_AM_I 확인 → SLEEP 해제 → DLPF·샘플레이트·풀스케일 설정
  imu.calibrate_gyro(100)        # 가만히 둔 상태에서 자이로 바이어스 보정
  d = imu.update(dt)             # 0x3B 부터 14바이트를 한 번에 읽고(burst) 상보필터로 roll, pitch 계산

센서 설정: DLPF 44Hz(CONFIG=3), 샘플레이트 = 1kHz/(1+19) = 50Hz, 자이로 ±250°/s(131 LSB), 가속도 ±2g(16384 LSB)
"""
import math
import time

import config

PWR_MGMT_1, SMPLRT_DIV, CONFIG, GYRO_CONFIG, ACCEL_CONFIG, WHO_AM_I = 0x6B, 0x19, 0x1A, 0x1B, 0x1C, 0x75
ACCEL_XOUT_H = 0x3B


class MPU6050:
    def __init__(self, bus_num=config.I2C_BUS, addr=config.MPU6050_ADDR):
        import smbus2                                           # 보드에서만 필요하므로 여기서 불러온다
        self.bus = smbus2.SMBus(bus_num)
        self.addr = addr
        who = self.bus.read_byte_data(addr, WHO_AM_I)           # IMU-1: WHO_AM_I 확인
        if who not in (0x68, 0x70, 0x71, 0x73):
            raise RuntimeError(f"MPU-6050 이 아닌 것 같다 (WHO_AM_I=0x{who:02X}, 기대 0x68)")
        print(f"[IMU] WHO_AM_I=0x{who:02X}")
        self.bus.write_byte_data(addr, PWR_MGMT_1, 0x00)        # SLEEP 해제
        time.sleep(0.1)
        self.bus.write_byte_data(addr, CONFIG, 0x03)            # DLPF 44Hz
        self.bus.write_byte_data(addr, SMPLRT_DIV, 19)          # 50Hz
        self.bus.write_byte_data(addr, GYRO_CONFIG, 0x00)       # ±250 °/s
        self.bus.write_byte_data(addr, ACCEL_CONFIG, 0x00)      # ±2 g
        self.gx_offset = self.gy_offset = self.gz_offset = 0.0
        self.roll = self.pitch = 0.0
        self.alpha = config.COMPLEMENTARY_ALPHA

    @staticmethod
    def _s16(hi, lo):                                           # 2의 보수 변환
        v = (hi << 8) | lo
        return v - 65536 if v >= 0x8000 else v

    def read_raw_scaled(self):
        """0x3B 부터 14바이트(가속도 6 + 온도 2 + 자이로 6)를 한 번에 읽는다"""
        b = self.bus.read_i2c_block_data(self.addr, ACCEL_XOUT_H, 14)
        ax, ay, az = (self._s16(b[i], b[i + 1]) / 16384.0 for i in (0, 2, 4))
        gx, gy, gz = (self._s16(b[i], b[i + 1]) / 131.0 for i in (8, 10, 12))
        return ax, ay, az, gx - self.gx_offset, gy - self.gy_offset, gz - self.gz_offset

    def calibrate_gyro(self, samples=100):
        print("[IMU] 자이로 캘리브레이션 중... 센서를 평평한 곳에 가만히 두세요.")
        sx = sy = sz = 0.0
        for _ in range(samples):
            _, _, _, gx, gy, gz = self.read_raw_scaled()
            sx += gx
            sy += gy
            sz += gz
            time.sleep(0.01)
        self.gx_offset, self.gy_offset, self.gz_offset = sx / samples, sy / samples, sz / samples
        print(f"[IMU] 보정 완료 (offset gx={self.gx_offset:.2f} gy={self.gy_offset:.2f} gz={self.gz_offset:.2f})")

    def update(self, dt):
        ax, ay, az, gx, gy, gz = self.read_raw_scaled()
        accel_roll = math.degrees(math.atan2(ay, math.sqrt(ax ** 2 + az ** 2)))
        accel_pitch = math.degrees(math.atan2(-ax, math.sqrt(ay ** 2 + az ** 2)))
        self.roll = self.alpha * (self.roll + gx * dt) + (1.0 - self.alpha) * accel_roll
        self.pitch = self.alpha * (self.pitch + gy * dt) + (1.0 - self.alpha) * accel_pitch
        return {"ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz, "roll": self.roll, "pitch": self.pitch}


def sample_row(d):
    """update() 결과를 제스처 특징 계산용 8채널 리스트로"""
    return [d["ax"], d["ay"], d["az"], d["gx"], d["gy"], d["gz"], d["roll"], d["pitch"]]


class Ticker:
    """절대 시각 기준으로 정확히 50Hz 주기를 잡고, 실제 dt 분포를 모은다 (IMU-2)"""

    def __init__(self, period=config.SAMPLE_PERIOD):
        self.period = period
        self.prev = time.monotonic()
        self.next = self.prev + period
        self.dts = []

    def wait(self):
        """다음 틱까지 기다리고, 직전 틱과의 실제 간격 dt(초)를 돌려준다"""
        sleep = self.next - time.monotonic()
        if sleep > 0:
            time.sleep(sleep)
        self.next += self.period
        now = time.monotonic()
        dt = now - self.prev
        self.prev = now
        self.dts.append(dt)
        return dt

    def report(self):
        d = self.dts[1:]
        if len(d) < 10:
            return "dt 표본이 부족하다"
        m = sum(d) / len(d)
        sd = (sum((x - m) ** 2 for x in d) / len(d)) ** 0.5
        return f"IMU dt: 평균 {m * 1000:.2f} ms (목표 {self.period * 1000:.0f}), 표준편차 {sd * 1000:.2f} ms, 최대 {max(d) * 1000:.2f} ms, 표본 {len(d)}"


if __name__ == "__main__":
    imu = MPU6050()
    imu.calibrate_gyro(100)
    print("[IMU] 50Hz 실시간 측정 (종료: Ctrl+C)")
    tk = Ticker()
    try:
        while True:
            dt = tk.wait()
            d = imu.update(dt)
            print(f"\rRoll {d['roll']:7.2f}°  Pitch {d['pitch']:7.2f}°  dt {dt * 1000:5.2f} ms", end="")
    except KeyboardInterrupt:
        print("\n" + tk.report())
