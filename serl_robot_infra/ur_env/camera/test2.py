import pyrealsense2 as rs
import numpy as np
import cv2
import time
from threading import Thread, Event
from queue import Queue
import traceback

class CameraTester:
    def __init__(self, camera_configs):
        self.camera_configs = camera_configs
        self.stop_event = Event()
        self.freeze_events = {}
        self.pipelines = {}
        self.threads = {}
        self.frame_queues = {}

    def setup_camera(self, name, config):
        pipeline = rs.pipeline()
        cfg = rs.config()
        
        if 'serial_number' in config and config['serial_number']:
            cfg.enable_device(config['serial_number'])
        
        dim = config.get('dim', (1280, 720))
        fps = config.get('fps', 15)
        exposure = config.get('exposure', 40000)
        
        # 只启用彩色流
        cfg.enable_stream(rs.stream.color, dim[0], dim[1], rs.format.bgr8, fps)
        
        # 启动管道
        pipeline.start(cfg)
        
        # 安全获取传感器
        try:
            device = pipeline.get_active_profile().get_device()
            sensors = device.query_sensors()
            
            # 查找颜色传感器
            color_sensor = None
            for sensor in sensors:
                # 检查是否是颜色传感器
                for profile in sensor.get_stream_profiles():
                    if profile.stream_type() == rs.stream.color:
                        color_sensor = sensor
                        break
                if color_sensor:
                    break
            
            if color_sensor:
                print(f"Found color sensor for {name}")
                color_sensor.set_option(rs.option.exposure, exposure)
            else:
                print(f"⚠️ Warning: No color sensor found for {name}, using first sensor")
                sensors[0].set_option(rs.option.exposure, exposure)
        except Exception as e:
            print(f"⚠️ Sensor config failed for {name}: {str(e)}")
            # 即使传感器设置失败也继续
        
        return pipeline

    def camera_thread(self, name, pipeline):
        try:
            while not self.stop_event.is_set():
                frames = pipeline.wait_for_frames(timeout_ms=5000)  # 增加超时时间
                color_frame = frames.get_color_frame()
                if not color_frame:
                    print(f"{name}: No color frame received")
                    self.freeze_events[name].set()
                    continue
                    
                frame = np.asanyarray(color_frame.get_data())
                self.frame_queues[name].put(frame)
        except Exception as e:
            print(f"Camera {name} thread failed: {str(e)}")
            traceback.print_exc()
            self.freeze_events[name].set()

    def start_test(self, test_duration=30):
        # 初始化所有相机
        for name, config in self.camera_configs.items():
            if not config or not config.get('serial_number'):  # 跳过空配置
                print(f"Skipping {name} (no config)")
                continue
                
            try:
                print(f"Initializing {name} (SN: {config['serial_number']})...")
                self.freeze_events[name] = Event()
                self.frame_queues[name] = Queue(maxsize=10)  # 减小队列大小
                self.pipelines[name] = self.setup_camera(name, config)
                
                t = Thread(target=self.camera_thread, args=(name, self.pipelines[name]), daemon=True)
                self.threads[name] = t
                t.start()
                print(f"{name} camera started")
            except Exception as e:
                print(f"Failed to initialize camera {name}: {str(e)}")
                self.freeze_events[name].set()

        # 运行测试
        print(f"\nTesting cameras for {test_duration} seconds...")
        start_time = time.time()
        last_check = start_time
        
        try:
            while time.time() - start_time < test_duration:
                time.sleep(0.5)  # 减少检查频率
                
                # 显示相机画面
                frames = {}
                for name in self.camera_configs:
                    if not self.camera_configs.get(name) or not self.camera_configs[name].get('serial_number'):
                        continue
                    
                    if not self.frame_queues[name].empty():
                        frames[name] = self.frame_queues[name].get()
                
                if frames:
                    # 水平拼接两个相机的画面
                    if len(frames) == 2:
                        combined = np.hstack((frames["wrist"], frames["overhead"]))
                    else:
                        combined = next(iter(frames.values()))
                    
                    cv2.imshow("Camera Feeds", combined)
                    cv2.waitKey(1)
                
                # 定期检查冻结状态
                if time.time() - last_check > 5:
                    print("\nCamera status:")
                    for name in self.camera_configs:
                        if not self.camera_configs.get(name) or not self.camera_configs[name].get('serial_number'):
                            continue
                        
                        if self.freeze_events[name].is_set():
                            print(f"  ⚠️ {name}: FROZEN")
                        else:
                            queue_size = self.frame_queues[name].qsize()
                            print(f"  ✅ {name}: RUNNING (frames: {queue_size})")
                    last_check = time.time()
        finally:
            cv2.destroyAllWindows()
        
        # 清理
        self.stop_event.set()
        print("\nStopping cameras...")
        for name, t in self.threads.items():
            t.join(timeout=1.0)
            print(f"{name} thread stopped")
            
        for name, pipeline in self.pipelines.items():
            try:
                pipeline.stop()
                print(f"{name} pipeline stopped")
            except:
                print(f"{name} pipeline already stopped")
        
        print("\nTest completed. Results:")
        for name in self.camera_configs:
            if not self.camera_configs.get(name) or not self.camera_configs[name].get('serial_number'):
                continue
                
            if self.freeze_events[name].is_set():
                print(f"❌ {name}: FAILED (freeze detected)")
            else:
                print(f"✅ {name}: PASSED")

# 两个相机的配置
REALSENSE_CAMERAS = {
    "wrist": {
        "serial_number": "218622276044",  # 手腕相机
        "dim": (1280, 720),
        "fps": 30,
        "exposure": 10000
    },
    "overhead": {
        "serial_number": "427622270691",  # 顶部相机，请替换为实际序列号
        "dim": (1280, 720),
        "fps": 30,
        "exposure": 10000
    },
    "overhead1": {
        "serial_number": "218622276405",  # 顶部相机，请替换为实际序列号
        "dim": (1280, 720),
        "fps": 30,
        "exposure": 10000
    }
}

if __name__ == "__main__":
    print("Starting camera test...")
    print(f"Testing with {len([c for c in REALSENSE_CAMERAS.values() if c])} camera(s)")
    
    tester = CameraTester(REALSENSE_CAMERAS)
    tester.start_test(test_duration=30)
