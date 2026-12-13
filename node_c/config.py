"""
config.py — Node C 설정값
"""
I2C_BUS = 1
MPU6050_ADDR = 0x68
SAMPLE_RATE_HZ = 50.0                     # IMU-2: 50 Hz 고정 주기
SAMPLE_PERIOD = 1.0 / SAMPLE_RATE_HZ      # 0.02 s
COMPLEMENTARY_ALPHA = 0.98                # 상보필터 α. 시정수 τ = α·dt/(1-α) = 0.98 × 0.02 / 0.02 ≈ 0.98 s (IMU-6)

# Node B 와 연결된 UART (L2). PBL 문서 4.6절: Node C 쪽은 /dev/ttyAMA0 (물리 핀 8·10)
# (B 쪽이 /dev/ttyAMA2 이고, C 보드에서는 ttyAMA0 이다. 옛 코드에는 ttyAMA2 로 되어 있었다.)
UART_PORT = "/dev/ttyAMA0"
UART_BAUD = 115200
