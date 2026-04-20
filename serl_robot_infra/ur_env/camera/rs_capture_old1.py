import numpy as np
import pyrealsense2 as rs  # Intel RealSense cross-platform open-source API
from lerobot.cameras import make_cameras_from_configs

class RSCapture:
    def get_device_serial_numbers(self):
        devices = rs.context().devices
        return [d.get_info(rs.camera_info.serial_number) for d in devices]

    def __init__(self, name, cam):
        self.cam = cam
        cam.connect()
        print(f"[CAM] {name} connected successfully.")

    def read(self):
        self.cam.read()

    def close(self):
        self.cam.close()