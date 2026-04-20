import queue
import threading

_STOP = object()   # 哨兵对象


class VideoCapture:
    def __init__(self, cap, name=None):
        self.cap = cap
        self.name = name or getattr(cap, "name", "VideoCapture")
        self.q = queue.Queue(maxsize=2)
        self.enable = True

        self.t = threading.Thread(target=self._reader, name=self.name)
        self.t.daemon = False
        self.t.start()

    def _reader(self):
        try:
            while self.enable:
                ret, frame = self.cap.read()
                if not ret:
                    break

                # 丢弃旧帧
                if not self.q.empty():
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        pass

                self.q.put(frame)
        finally:
            # 通知 consumer 退出
            try:
                self.q.put_nowait(_STOP)
            except queue.Full:
                pass

    def read(self, timeout=1.0):
        item = self.q.get(timeout=timeout)
        if item is _STOP:
            raise RuntimeError("VideoCapture closed")
        return item

    def close(self):
        # 1️⃣ 停止 reader 循环
        self.enable = False

        # 2️⃣ 强制释放底层资源（关键）
        try:
            if hasattr(self.cap, "release"):
                self.cap.release()
            elif hasattr(self.cap, "close"):
                self.cap.close()
        except Exception:
            pass

        # 3️⃣ 等待线程退出（设定超时，避免死锁）
        self.t.join(timeout=2.0)

        # 4️⃣ 清空队列
        with self.q.mutex:
            self.q.queue.clear()
