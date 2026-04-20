""" Test the spacemouse output with filtered action. """
import time
import numpy as np
from collections import deque
from ur_env.spacemouse.spacemouse_expert import SpaceMouseExpert

class ActionFilter:
    def __init__(self, window_size=3, relative_threshold=0.3):
        """
        初始化滑动平均 + 主导方向筛选过滤器

        Args:
            window_size (int): 滑动窗口大小
            relative_threshold (float): 保留阈值（相对于最大方向的比例）
        """
        self.window_size = window_size
        self.relative_threshold = relative_threshold
        self.history = deque(maxlen=window_size)

    def filter(self, action):
        """
        根据历史均值进行相对强度筛选。

        Args:
            action (np.ndarray): 当前帧的 6 维动作向量

        Returns:
            np.ndarray: 筛选后的动作向量
        """
        self.history.append(action)
        avg_action = np.mean(self.history, axis=0)

        abs_avg_action = np.abs(avg_action)
        max_val = np.max(abs_avg_action)

        if max_val < 1e-6:
            return np.zeros_like(action)

        retain_mask = abs_avg_action >= (self.relative_threshold * max_val)
        return action * retain_mask


def test_spacemouse():
    """Test the SpaceMouseExpert class interactively."""
    spacemouse0 = SpaceMouseExpert()
    action_filter = ActionFilter(window_size=5, relative_threshold=0.5)

    with np.printoptions(precision=3, suppress=True):
        while True:
            action, buttons = spacemouse0.get_action()
            filtered_action = action_filter.filter(action)
            print(f"Spacemouse action: {filtered_action}, buttons: {buttons}")
            time.sleep(0.1)


def main():
    """Call spacemouse test."""
    test_spacemouse()


if __name__ == "__main__":
    main()
