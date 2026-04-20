import numpy as np
import pyrealsense2 as rs  # Intel RealSense cross-platform open-source API


class RSCapture:
    def get_device_serial_numbers(self):
        devices = rs.context().devices
        return [d.get_info(rs.camera_info.serial_number) for d in devices]

    def __init__(self, name, serial_number, dim=(640, 480), fps=15, depth=False, exposure=40000):
        self.name = name
        print("serial.number:", serial_number)
        print("self.get_device_serial_numbers:", self.get_device_serial_numbers())

        assert serial_number in self.get_device_serial_numbers()
        self.serial_number = serial_number
        self.depth = depth
        self.pipe = rs.pipeline()
        self.cfg = rs.config()
        self.cfg.enable_device(self.serial_number)
        self.cfg.enable_stream(rs.stream.color, dim[0], dim[1], rs.format.bgr8, fps)
        # if self.depth:
        #     self.cfg.enable_stream(rs.stream.depth, dim[0], dim[1], rs.format.z16, fps)
        

        # Create an align object
        # rs.align allows us to perform alignment of depth frames to others frames
        # The "align_to" is the stream type to which we plan to align depth frames.
        
        align_to = rs.stream.color
        self.align = rs.align(align_to)

        try:
            self.profile = self.pipe.start(self.cfg)
        
            # ====== 核心修改：安全的传感器设置 ======
            # 查找颜色传感器而不是硬编码索引
            device = self.pipe.get_active_profile().get_device()
            sensors = device.query_sensors()
            color_sensor = None
        
            # 查找支持颜色流的传感器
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

            # return self.pipe
        
        except Exception as e:
            print(f"⚠️ Failed to start pipeline for {name}: {str(e)}")
            # 安全停止管道（忽略停止时的错误）
            try:
                self.pipe.stop()
            except:
                pass
            raise RuntimeError(f"Cannot initialize camera {name}") from e
        
       

    def read(self):
        frames = self.pipe.wait_for_frames(10000)
        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        if self.depth:
            depth_frame = aligned_frames.get_depth_frame()

        if color_frame.is_video_frame():
            image = np.asarray(color_frame.get_data())
            if self.depth and depth_frame.is_depth_frame():
                depth = np.expand_dims(np.asarray(depth_frame.get_data()), axis=2)
                return True, np.concatenate((image, depth), axis=-1)
            else:
                return True, image
        else:
            return False, None

    def close(self):
        self.pipe.stop()
        self.cfg.disable_all_streams()