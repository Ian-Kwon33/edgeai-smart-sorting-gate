"""
uart_link.py — UART 링크 (수신 스레드 + 하트비트 + ACK 재전송)   · Node A, B, C 가 모두 같이 쓴다
==========================================================================
  link = UartLink("/dev/ttyAMA0")             # 진짜 UART
  link = UartLink("socket://127.0.0.1:5555")  # 컴퓨터/한 Pi 안에서 시험할 때 (접속하는 쪽)
  link = UartLink("listen://127.0.0.1:5555")  # 시험할 때 기다리는 쪽 (B 를 시뮬레이션할 때)
  link.start()
  msg = link.poll(timeout=0.5)                # 받은 메시지 한 개 {"type","seq","payload","time"} 또는 None
  r = link.send(protocol.RESULT, payload, need_ack=True)    # {"ok","tries","seq"}  (ACK 올 때까지 기다린다)
  link.send_async(type, payload, need_ack=True, callback=f) # 기다리지 않고 별도 스레드에서 보낸다 (B 의 제어 루프용)
  link.ack(seq) / link.nack(seq)              # manual_ack 로 지정한 메시지에 직접 답할 때
  link.close()

규칙 (protocol.py 와 같은 COM-2~4)
  - 수신 : 바이트를 모아 헤더로 동기화, 쪼개지거나 붙은 패킷 처리, 체크섬이 틀리면 NACK
  - ACK 필요한 메시지 : 300ms 안에 ACK 가 없으면 최대 2번 다시 보낸다 (같은 SEQ). NACK 을 받아도 다시 보낸다
  - 같은 SEQ 의 ACK 필요 메시지가 다시 오면 처리하지 않고 ACK 만 보낸다
  - 하트비트 : 1초마다 보내고, 상대의 것을 받으면 시각을 기록한다 (3초 이상 없으면 peer_alive() 가 False)
  - manual_ack : 이 종류의 메시지는 링크가 자동으로 ACK 하지 않는다. 받은 쪽 프로그램이 '실제로 처리한 뒤'
                 ack(seq) 를 불러야 한다 (확장2 에서 "파라미터가 반영된 뒤에 ACK" 를 지키기 위해 쓴다).
                 처리 중에 같은 SEQ 가 또 오면 무시하고, 이미 ACK 한 SEQ 가 또 오면 ACK 만 다시 보낸다.
"""
import os
import queue
import socket
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P  # noqa: E402


class SocketIO:
    """TCP 소켓을 시리얼 포트처럼 쓰는 어댑터 (이미 연결된 소켓)"""
    in_waiting = 0

    def __init__(self, sock):
        sock.settimeout(0.05)
        self.sock = sock

    def read(self, n=1):
        try:
            d = self.sock.recv(4096)
        except socket.timeout:
            return b""
        if d == b"":
            raise ConnectionResetError("상대가 연결을 닫았다")
        return d

    def write(self, b):
        self.sock.sendall(b)

    def close(self):
        self.sock.close()


class ListenSocketIO:
    """시험용: 이 포트에서 상대가 접속하길 기다리는 어댑터. 접속 전에는 읽기는 빈 값, 쓰기는 버린다.
    상대가 끊으면 다시 접속을 기다린다 (A, C 를 껐다 켜도 B 시뮬레이션이 계속 돈다)."""
    in_waiting = 0

    def __init__(self, host, port):
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind((host, port))
        self.srv.listen(1)
        self.srv.settimeout(0.05)
        self.conn = None

    def read(self, n=1):
        if self.conn is None:
            try:
                self.conn, _ = self.srv.accept()
                self.conn.settimeout(0.05)
            except socket.timeout:
                return b""
        try:
            d = self.conn.recv(4096)
        except socket.timeout:
            return b""
        except OSError:
            d = b""
        if d == b"":
            self.conn.close()
            self.conn = None
            return b""
        return d

    def write(self, b):
        if self.conn is not None:
            try:
                self.conn.sendall(b)
            except OSError:
                pass

    def close(self):
        for s in (self.conn, self.srv):
            try:
                s.close()
            except Exception:
                pass


def open_port(port, baud=P.BAUD):
    """'/dev/ttyAMA0' 같은 장치, 'socket://host:port', 'listen://host:port' 를 열어 돌려준다"""
    if port.startswith("listen://"):
        host, num = port[len("listen://"):].rsplit(":", 1)
        return ListenSocketIO(host, int(num))
    import serial
    return serial.serial_for_url(port, baudrate=baud, timeout=0.05)          # 8N1 기본값


class UartLink:
    def __init__(self, port=None, io=None, baud=P.BAUD, name="A", heartbeat=True, verbose=False,
                 ack_timeout=P.ACK_TIMEOUT_S, retries=P.MAX_RETRIES, manual_ack=()):
        self.io = io if io is not None else open_port(port, baud)
        self.name, self.verbose = name, verbose
        self.ack_timeout, self.retries = ack_timeout, retries
        self.manual_ack = set(manual_ack)
        self.parser = P.Parser()
        self.rx = queue.Queue()
        self.stats = dict(tx=0, rx=0, ack_rx=0, nack_rx=0, nack_tx=0, retx=0, dup=0, badsum=0, send_fail=0)
        self.last_hb = None
        self.peer_uptime = None
        self.last_status = None
        self.closed = False
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._tx_lock = threading.Lock()
        self._waiters = {}
        self._last_in = {}
        self._manual = {}                                           # (type, seq) → "pending" | "done"
        self._stop = threading.Event()
        self._t0 = time.time()
        self._threads = [threading.Thread(target=self._rx_loop, daemon=True)]
        if heartbeat:
            self._threads.append(threading.Thread(target=self._hb_loop, daemon=True))

    # ── 시작·종료 ──
    def start(self):
        for t in self._threads:
            t.start()
        return self

    def close(self):
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1.0)
        try:
            self.io.close()
        except Exception:
            pass

    def _log(self, msg):
        if self.verbose:
            print(f"[{self.name} +{time.time() - self._t0:6.2f}s] {msg}", flush=True)

    # ── 보내기 ──
    def _next_seq(self):
        with self._seq_lock:
            s = self._seq
            self._seq = (self._seq + 1) & 0xFF
            return s

    def _write(self, frame):
        """프레임 전송. 포트가 끊기거나 상대가 연결을 닫아도 프로그램이 죽지 않게 False 만 돌려준다"""
        try:
            with self._tx_lock:
                self.io.write(frame)
        except Exception as e:
            if not self.closed:
                self._log(f"전송 오류: {e}")
            self.closed = True
            return False
        self.stats["tx"] += 1
        return True

    def send_raw(self, frame):
        """이미 만들어진 바이트(일부러 깨뜨린 프레임 등)를 그대로 보낸다 — 결함 주입(COM-5)용"""
        return self._write(frame)

    def send(self, type_, payload=b"", need_ack=False, ack_timeout=None, retries=None):
        """need_ack=True 이면 ACK 가 올 때까지 기다린다. 결과 {"ok","tries","seq","ms"}.
        ack_timeout, retries 를 주면 이 메시지만 다른 값으로 보낸다 (기본은 300ms, 2번)"""
        seq = self._next_seq()
        frame = P.build(type_, seq, payload)
        t0 = time.perf_counter()
        if not need_ack:
            return {"ok": self._write(frame), "tries": 1, "seq": seq, "ms": 0.0}
        timeout = self.ack_timeout if ack_timeout is None else ack_timeout
        n_retry = self.retries if retries is None else retries
        w = {"ev": threading.Event(), "res": None}
        self._waiters[seq] = w
        tries = 0
        try:
            for tries in range(1, n_retry + 2):                       # 처음 1번 + 다시 보내기 n_retry 번
                if tries > 1:
                    self.stats["retx"] += 1
                if not self._write(frame):                          # 링크가 끊겼다 → 더 시도해도 소용없다
                    break
                if w["ev"].wait(timeout) and w["res"] == "ack":
                    return {"ok": True, "tries": tries, "seq": seq, "ms": (time.perf_counter() - t0) * 1000}
                w["ev"].clear()                                     # 시간 초과 또는 NACK → 다시
            self.stats["send_fail"] += 1
            return {"ok": False, "tries": tries, "seq": seq, "ms": (time.perf_counter() - t0) * 1000}
        finally:
            self._waiters.pop(seq, None)

    def send_async(self, type_, payload=b"", need_ack=False, callback=None, **kw):
        """기다리지 않고 별도 스레드에서 보낸다. 끝나면 callback(결과 dict) 를 부른다"""
        def work():
            r = self.send(type_, payload, need_ack=need_ack, **kw)
            if callback is not None:
                try:
                    callback(r)
                except Exception as e:
                    self._log(f"callback 오류: {e}")
        threading.Thread(target=work, daemon=True).start()

    def ack(self, seq):
        """manual_ack 메시지를 처리한 뒤 ACK 를 보낸다"""
        for key in list(self._manual):
            if key[1] == seq:
                self._manual[key] = "done"
        return self._write(P.build(P.ACK, self._next_seq(), bytes([seq])))

    def nack(self, seq):
        """manual_ack 메시지를 처리할 수 없을 때 NACK 을 보낸다 (보낸 쪽이 다시 보낸다)"""
        for key in list(self._manual):
            if key[1] == seq:
                del self._manual[key]
        self.stats["nack_tx"] += 1
        return self._write(P.build(P.NACK, self._next_seq(), bytes([seq])))

    # ── 받기 ──
    def poll(self, timeout=0.5):
        try:
            return self.rx.get(timeout=timeout)
        except queue.Empty:
            return None

    def peer_alive(self):
        return self.last_hb is not None and time.time() - self.last_hb < P.HEARTBEAT_MISS * P.HEARTBEAT_PERIOD_S

    def peer_seen(self):
        """한 번이라도 상대의 하트비트를 받았는가 (처음부터 연결이 없는 것과 끊긴 것을 구분할 때)"""
        return self.last_hb is not None

    def _rx_loop(self):
        while not self._stop.is_set():
            try:
                data = self.io.read(self.io.in_waiting or 1)
            except Exception as e:                                  # 포트가 닫혔거나 연결이 끊겼다
                if not self._stop.is_set():
                    self.closed = True
                    self._log(f"수신 중단: {e}")
                break
            for ev in self.parser.feed(data):
                self._handle(ev)

    def _handle(self, ev):
        if ev["kind"] == "badsum":                                  # COM-2 : 체크섬이 틀리면 NACK
            self.stats["badsum"] += 1
            self.stats["nack_tx"] += 1
            self._log(f"체크섬 오류 seq={ev['seq']} → NACK")
            self._write(P.build(P.NACK, self._next_seq(), bytes([ev["seq"]])))
            return
        self.stats["rx"] += 1
        t, seq, pl = ev["type"], ev["seq"], ev["payload"]
        self._log("수신 " + P.describe(ev))
        if t in (P.ACK, P.NACK):
            target = pl[0] if pl else None
            w = self._waiters.get(target)
            self.stats["ack_rx" if t == P.ACK else "nack_rx"] += 1
            if w is not None:
                w["res"] = "ack" if t == P.ACK else "nack"
                w["ev"].set()
            return
        if t == P.HEARTBEAT:
            self.last_hb = time.time()
            if len(pl) >= 2:
                self.peer_uptime = P.unpack_heartbeat(pl)
            return
        if t in self.manual_ack:                                    # 처리한 뒤에 ack(seq) 로 직접 답한다
            state = self._manual.get((t, seq))
            if state is not None:                                   # 같은 SEQ 가 또 왔다
                self.stats["dup"] += 1
                if state == "done":
                    self._write(P.build(P.ACK, self._next_seq(), bytes([seq])))
                return
            self._manual[(t, seq)] = "pending"
            if len(self._manual) > 64:                              # 오래된 기록은 지운다
                del self._manual[next(iter(self._manual))]
            self.rx.put({"type": t, "seq": seq, "payload": pl, "time": time.time(), "manual": True})
            return
        if t in P.ACK_REQUIRED:                                     # COM-3 : ACK 를 보내고, 같은 SEQ 가 또 오면 처리는 안 한다
            self._write(P.build(P.ACK, self._next_seq(), bytes([seq])))
            if self._last_in.get(t) == seq:
                self.stats["dup"] += 1
                return
            self._last_in[t] = seq
        if t == P.STATUS and len(pl) >= 4:
            self.last_status = P.unpack_status(pl)
        self.rx.put({"type": t, "seq": seq, "payload": pl, "time": time.time()})

    def _hb_loop(self):
        while not self._stop.is_set():
            try:
                self._write(P.build(P.HEARTBEAT, self._next_seq(), P.pack_heartbeat(int(time.time() - self._t0))))
            except Exception:
                break
            self._stop.wait(P.HEARTBEAT_PERIOD_S)
