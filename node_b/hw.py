"""
hw.py — Node B 의 하드웨어 부분 (조이스틱·조도센서 ADC, LED, 버튼, 서보)
==========================================================================
node_b_main.py 는 이 파일의 함수만 부르고, 핀·라이브러리 이야기는 여기에만 있다.
  RealHardware : 진짜 Pi 5 (MCP3208, gpiozero, rpi_hardware_pwm)   ← 보드에서 쓰는 것
  SimHardware  : 컴퓨터에서 시험할 때 (--sim). 센서 값은 JSON 파일에서 읽는다
                 {"ambient": 1500, "joy_x": 2048, "joy_y": 2048, "button": 0}   (ambient 가 클수록 어둡다)

핀 번호는 팀이 이미 확인한 값 그대로다 (조이스틱 Y=CH1, X=CH2, 조도 CdS=CH3, 버튼 GPIO17,
백색 LED GPIO25, 초록 GPIO27, 빨강 GPIO22, 서보 GPIO12).
"""
import json
import os
import time

SPI_BUS, SPI_DEVICE = 0, 0
BUTTON_GPIO = 17
WHITE_LED_GPIO = 25
GREEN_LED_GPIO = 27
RED_LED_GPIO = 22
SERVO_CHANNEL, SERVO_CHIP = 0, 0           # GPIO12 = PWM0 (dtoverlay=pwm-2chan)


class RealHardware:
    def __init__(self):
        import spidev
        from gpiozero import Button, DigitalOutputDevice, PWMLED
        self.spi = spidev.SpiDev()
        self.spi.open(SPI_BUS, SPI_DEVICE)
        self.spi.max_speed_hz = 1000000
        self.spi.mode = 0
        self.white = PWMLED(WHITE_LED_GPIO)
        self.green = DigitalOutputDevice(GREEN_LED_GPIO)
        self.red = DigitalOutputDevice(RED_LED_GPIO)
        self.button = Button(BUTTON_GPIO, pull_up=True, bounce_time=0.05)
        self.pwm = None

    # MCP3208 에서 channel 을 samples 번 읽어 평균
    def read_adc(self, channel, samples=4):
        values = []
        for _ in range(samples):
            tx = [0x06 | ((channel >> 2) & 0x01), (channel & 0x03) << 6, 0x00]
            rx = self.spi.xfer2(tx)
            values.append(((rx[1] & 0x0F) << 8) | rx[2])
        return sum(values) / len(values)

    def set_white_led(self, duty):               # 0.0 ~ 1.0
        self.white.value = max(0.0, min(1.0, duty))

    def set_status_leds(self, green, red):
        self.green.on() if green else self.green.off()
        self.red.on() if red else self.red.off()

    def button_pressed(self):
        return self.button.is_pressed

    # ── 서보 (HW PWM 50 Hz) ──
    def servo_start(self):
        from rpi_hardware_pwm import HardwarePWM
        self.pwm = HardwarePWM(pwm_channel=SERVO_CHANNEL, hz=50, chip=SERVO_CHIP)
        self.pwm.start(7.5)

    def servo_set_pulse(self, pulse_us):
        self.pwm.change_duty_cycle(pulse_us / 20000 * 100)

    def servo_stop(self):                        # E-STOP·FAULT 에서는 PWM 출력을 바로 끊는다 (ACT-5)
        if self.pwm is not None:
            self.pwm.stop()
            self.pwm = None

    def close(self):
        for fn in (self.servo_stop, self.white.off, self.white.close, self.green.off, self.green.close,
                   self.red.off, self.red.close, self.button.close, self.spi.close):
            try:
                fn()
            except Exception:
                pass


class SimHardware:
    """컴퓨터 시험용. 흰 LED 가 밝아질수록 조도 값(ADC)이 내려가는 간단한 모델을 쓴다"""

    def __init__(self, ctl_path=None):
        self.ctl_path = ctl_path
        self.ctl = {"ambient": 1500, "joy_x": 2048, "joy_y": 2048, "button": 0}
        self._mtime = 0
        self._last_read = 0.0
        self.white_duty = 0.0
        self.servo_on = False
        self.pulse = None
        self.leds = (False, False)
        self.servo_log = []                      # (시각, 펄스)  — 시험 코드가 확인할 수 있게

    def _refresh(self):
        now = time.time()
        if not self.ctl_path or now - self._last_read < 0.03:
            return
        self._last_read = now
        try:
            m = os.path.getmtime(self.ctl_path)
            if m != self._mtime:
                with open(self.ctl_path, encoding="utf-8") as f:
                    self.ctl.update(json.load(f))
                self._mtime = m
        except (OSError, ValueError):
            pass

    def read_adc(self, channel, samples=4):
        self._refresh()
        if channel == 1:
            return float(self.ctl["joy_y"])
        if channel == 2:
            return float(self.ctl["joy_x"])
        return max(0.0, float(self.ctl["ambient"]) - 1800.0 * self.white_duty)   # 조도

    def set_white_led(self, duty):
        self.white_duty = max(0.0, min(1.0, duty))

    def set_status_leds(self, green, red):
        self.leds = (green, red)

    def button_pressed(self):
        self._refresh()
        return bool(self.ctl["button"])

    def servo_start(self):
        self.servo_on = True

    def servo_set_pulse(self, pulse_us):
        self.pulse = pulse_us
        self.servo_log.append((time.time(), pulse_us))

    def servo_stop(self):
        self.servo_on = False

    def close(self):
        pass
