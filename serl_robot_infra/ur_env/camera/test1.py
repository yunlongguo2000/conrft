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
        
        dim = config.get('dim', (640, 480))
        fps = config.get('fps', 15)
        exposure = config.get('exposure', 40000)
        
        cfg.enable_stream(rs.stream.color, dim[0], dim[1], rs.format.bgr8, fps)
        
        try:
            pipeline.start(cfg)
            
            # ====== 关键修改1: 安全查找颜色传感器 ======
            device = pipeline.get_active_profile().get_device()
            sensors = device.query_sensors()
            
            # 查找颜色传感器
            color_sensor = None
            for sensor in sensors:
                # 检查传感器是否支持颜色流
                for profile in sensor.get_stream_profiles():
                    if profile.stream_type() == rs.stream.color:
                        color_sensor = sensor
                        break
                if color_sensor:
                    break
            
            # 设置曝光 - 使用找到的颜色传感器或第一个可用传感器
            if color_sensor:
                print(f"Found color sensor for {name}")
                color_sensor.set_option(rs.option.exposure, exposure)
            elif sensors:  # 回退到第一个传感器
                print(f"⚠️ Using first sensor as fallback for {name}")
                sensors[0].set_option(rs.option.exposure, exposure)
            # ====== 修改结束 ======
            
            return pipeline
        except Exception as e:
            print(f"⚠️ Failed to start pipeline for {name}: {str(e)}")
            # 确保清理资源
            pipeline.stop()
            raise e

    def camera_thread(self, name, pipeline):
        try:
            while not self.stop_event.is_set():
                # ====== 关键修改2: 增加超时时间 ======
                frames = pipeline.wait_for_frames(timeout_ms=5000)  # 5秒超时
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
            if not config:  # 跳过空配置
                print(f"Skipping {name} (empty config)")
                continue
                
            try:
                self.freeze_events[name] = Event()
                self.frame_queues[name] = Queue(maxsize=10)  # 增加队列大小
                self.pipelines[name] = self.setup_camera(name, config)
                
                t = Thread(target=self.camera_thread, args=(name, self.pipelines[name]), daemon=True)
                self.threads[name] = t
                t.start()
                print(f"Started camera thread for {name}")
            except Exception as e:
                print(f"Failed to initialize camera {name}: {str(e)}")
                self.freeze_events[name].set()

        # 运行测试
        print(f"Testing cameras for {test_duration} seconds...")
        start_time = time.time()
        last_check = start_time
        
        try:
            while time.time() - start_time < test_duration:
                time.sleep(0.5)  # 减少CPU占用
                
                # 显示相机画面
                frames = {}
                for name in self.camera_configs:
                    if not config or name not in self.frame_queues:
                        continue
                    
                    if not self.frame_queues[name].empty():
                        frames[name] = self.frame_queues[name].get()
                
                # 显示所有相机画面
                if frames:
                    for cam_name, frame in frames.items():
                        cv2.imshow(cam_name, frame)
                    cv2.waitKey(1)
                
                # 定期检查冻结状态
                if time.time() - last_check > 2:
                    print("\nCamera status at", time.strftime("%H:%M:%S"))
                    for name in self.camera_configs:
                        if not self.camera_configs[name]:
                            continue
                            
                        if self.freeze_events[name].is_set():
                            print(f"⚠️ Camera {name}: FROZEN")
                        else:
                            queue_size = self.frame_queues[name].qsize()
                            print(f"✅ Camera {name}: RUNNING (frames in queue: {queue_size})")
                    last_check = time.time()
        finally:
            cv2.destroyAllWindows()
        
        # 清理
        self.stop_event.set()
        print("\nStopping camera threads...")
        for name, t in self.threads.items():
            t.join(timeout=1.0)
            print(f"Stopped thread for {name}")
            
        print("Stopping pipelines...")
        for name, pipeline in self.pipelines.items():
            try:
                pipeline.stop()
                print(f"Stopped pipeline for {name}")
            except:
                print(f"Failed to stop pipeline for {name}")
        
        print("\nTest completed. Results:")
        for name in self.camera_configs:
            if not self.camera_configs[name]:
                continue
                
            if self.freeze_events[name].is_set():
                print(f"❌ Camera {name}: FAILED (freeze detected)")
            else:
                print(f"✅ Camera {name}: PASSED")

# 使用你的相机配置
REALSENSE_CAMERAS = {
    "wrist": {
        "serial_number": "218622276044",
        "dim": (1280, 720),  # 降低分辨率测试
        "exposure": 10000,
        "fps": 15
    },
    "side": {
        "serial_number": "427622270691",
        "dim": (1280, 720),  # 降低分辨率测试
        "exposure": 1000,
        "fps": 15
    },
    "wrist1": {
        "serial_number": "218622276405",
        "dim": (640, 480),  # 降低分辨率测试
        "exposure": 1000,
        "fps": 15
    },
}

if __name__ == "__main__":
    print("Starting camera test with safer sensor detection")
    tester = CameraTester(REALSENSE_CAMERAS)
    tester.start_test(test_duration=60)  # 测试60秒