import os
import numpy as np
import gymnasium as gym
import cv2
import copy
from scipy.spatial.transform import Rotation


from typing import Dict

from ur_env.camera.video_capture import VideoCapture
from ur_env.camera.rs_capture import RSCapture
from ur_env.utils.rotations import euler_2_quat



    def clip_safety_box(self, pose: np.ndarray) -> np.ndarray:
        """Clip the pose to be within the safety box."""
        pose = pose.copy()
        print("pose1:",pose)
        print("xyz_bounding_box_low:",self.xyz_bounding_box.low)
        print("xyz_bounding_box_high:",self.xyz_bounding_box.high)
        pose[:3] = np.clip(
            pose[:3], self.xyz_bounding_box.low, self.xyz_bounding_box.high
        )
        print("pose2:",pose)

        try:
            euler = Rotation.from_quat(pose[3:]).as_euler("xyz")
        except ValueError  as e :
            print(f"Error occurred: {e}")
            return pose
        # Clip first euler angle separately due to discontinuity from pi to -pi
        print("rpy.bounding_box_low:",self.rpy_bounding_box.low)
        print("rpy.bounding_box_high:",self.rpy_bounding_box.high)
        print("euler1:",euler)
        sign = np.sign(euler[0])
        euler[0] = sign * (
            np.clip(
                np.abs(euler[0]),
                self.rpy_bounding_box.low[0],
                self.rpy_bounding_box.high[0],
            )
        )
        
        euler[1:] = np.clip(
            euler[1:], self.rpy_bounding_box.low[1:], self.rpy_bounding_box.high[1:]
        )
        print("euler2:",euler)
        pose[3:] = Rotation.from_euler("xyz", euler).as_quat()
        print("pose3:",pose)
        pose[3:] /= np.linalg.norm(pose[3:])  # 显式归一化
        print("pose4:",pose)
        return pose
    