import multiprocessing
import numpy as np
from pynput import keyboard  # 使用 pynput 替代 keyboard
from typing import List


class KeyboardExpert:
    def __init__(self, step_size: float = 0.6):
        """Keyboard expert that produces a 6-DOF action vector.

        Args:
            step_size: scalar to multiply the unit direction values from the
                key mapping. This represents the distance/angle to apply per
                key press (for example meters or radians). Default 0.1.
        """
        # Manager to handle shared state between processes
        self.manager = multiprocessing.Manager()
        self.latest_data = self.manager.dict()
        self.latest_data["action"] = [0.0] * 6  # Initial state (for 6DOF)
        self.latest_data["buttons"] = [0, 0, 0]  # Initial buttons state

        # step_size is used to scale the direction values (1.0/-1.0) into
        # a real distance/angle per key press. Set before starting the
        # keyboard-reading process so the child process inherits it.
        self.step_size = step_size

        # Start a process to continuously read keyboard input
        self.process = multiprocessing.Process(target=self._read_keyboard)
        self.process.daemon = True
        self.process.start()

    def _read_keyboard(self):
        # 定义按键映射
        # key_mapping = {
        #     'q': (0, 1.0),  # Forward on the 'y' axis
        #     'w': (0, -1.0),  # Backward on the 'y' axis
        #     'a': (1, 1.0),  # Left on the 'x' axis
        #     's': (1, -1.0),  # Right on the 'x' axis
        #     'z': (2, 1.0),  # Up on the 'z' axis
        #     'x': (2, -1.0),  # Down on the 'z' axis
        #     'e': (3, 1.0),  # Rotate along 'roll' axis
        #     'r': (3, -1.0),  # Rotate opposite of 'roll'
        #     'd': (4, 1.0),  # Rotate along 'pitch' axis
        #     'f': (4, -1.0),  # Rotate opposite of 'pitch'
        #     'c': (5, 1.0),  # Rotate along 'yaw' axis
        #     'v': (5, -1.0),  # Rotate opposite of 'yaw'
        #     'o': ('button', 0, 1.0),  # Button 0
        #     'l': ('button', 1, 1.0),  # Button 1
        # }
        key_mapping = {
            'z': (-1, 0.0),  # Forward on the 'y' axis
            's': (0, 1.0),  # Forward on the 'y' axis
            'w': (0, -1.0),  # Backward on the 'y' axis
            'd': (1, 1.0),  # Left on the 'x' axis
            'a': (1, -1.0),  # Right on the 'x' axis
            'q': (2, 1.0),  # Up on the 'z' axis
            'e': (2, -1.0),  # Down on the 'z' axis
            'r': (3, 1.0),  # Rotate along 'roll' axis
            't': (3, -1.0),  # Rotate opposite of 'roll'
            'g': (4, 1.0),  # Rotate along 'pitch' axis
            'f': (4, -1.0),  # Rotate opposite of 'pitch'
            'b': (5, 1.0),  # Rotate along 'yaw' axis
            'v': (5, -1.0),  # Rotate opposite of 'yaw'
            'l': ('button', 0, 1.0),  # Button 0
            'o': ('button', 1, 1.0),  # Button 1
            '[': ('button', 2, 1.0),  # Button 2
        }

        # 按键状态字典
        key_state = {key: False for key in key_mapping.keys()}

        def on_press(key):
            try:
                key_char = key.char
                if key_char in key_mapping:
                    key_state[key_char] = True
                    self._update_action(key_mapping, key_state)
            except AttributeError:
                pass

        def on_release(key):
            try:
                key_char = key.char
                if key_char in key_mapping:
                    key_state[key_char] = False
                    self._update_action(key_mapping, key_state)
            except AttributeError:
                pass

        # 启动键盘监听器
        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.start()
        listener.join()

    def _update_action(self, key_mapping, key_state):
        action = [0.0] * 6
        buttons = [0, 0, 0]

        for key, value in key_state.items():
            if value:  # 如果按键被按下
                mapping = key_mapping[key]
                if mapping[0] == 'button':  # 处理按钮
                    buttons[mapping[1]] = mapping[2]
                elif mapping[0] == -1:
                    pass
                else:  # 处理动作
                    # scale the unit direction by the configured step size
                    if mapping[0] == 3 or mapping[0] == 4 or mapping[0] ==5:
                        action[mapping[0]] = mapping[1] * self.step_size * 2.5
                    else:
                        action[mapping[0]] = mapping[1] * self.step_size

        # 更新共享状态
        self.latest_data["action"] = action
        self.latest_data["buttons"] = buttons

    def get_action(self) -> List[float]:
        buttons = self.latest_data["buttons"]
        return self.latest_data["action"], buttons

    def get_buttons(self) -> List[int]:
        return self.latest_data["buttons"]


class DualKeyboardExpert:
    def __init__(self, step_size: float = 0.1):
        """Keyboard expert for two agents (12-DOF action vector).

        Args:
            step_size: scalar to multiply unit direction values from the key
                mapping. Default 0.01.
        """
        # Manager to handle shared state between processes
        self.manager = multiprocessing.Manager()
        self.latest_data = self.manager.dict()
        self.latest_data["action"] = [0.0] * 12  # Initial state (for 12DOF)
        self.latest_data["buttons"] = [0, 0, 0, 0]  # Initial buttons state

        # Start a process to continuously read keyboard input
        self.process = multiprocessing.Process(target=self._read_keyboard)
        self.process.daemon = True
        self.process.start()

    def _read_keyboard(self):
        # 定义按键映射
        key_mapping = {
            'q': (0, 1.0),  # Forward on the 'y' axis
            'w': (0, -1.0),  # Backward on the 'y' axis
            'a': (1, 1.0),  # Left on the 'x' axis
            's': (1, -1.0),  # Right on the 'x' axis
            'z': (2, 1.0),  # Up on the 'z' axis
            'x': (2, -1.0),  # Down on the 'z' axis
            'e': (3, 1.0),  # Rotate along 'roll' axis
            'r': (3, -1.0),  # Rotate opposite of 'roll'
            'd': (4, 1.0),  # Rotate along 'pitch' axis
            'f': (4, -1.0),  # Rotate opposite of 'pitch'
            'c': (5, 1.0),  # Rotate along 'yaw' axis
            'v': (5, -1.0),  # Rotate opposite of 'yaw'
            't': (6, 1.0),
            'y': (6, -1.0),
            'g': (7, 1.0),
            'h': (7, -1.0),
            'b': (8, 1.0),
            'n': (8, -1.0),
            'u': (9, 1.0),
            'i': (9, -1.0),
            'j': (10, 1.0),
            'k': (10, -1.0),
            'o': (11, 1.0),
            'p': (11, -1.0),
            '1': ('button', 0, 1.0),  # Button 1
            '2': ('button', 1, 1.0),  # Button 0
            '3': ('button', 2, 1.0),  # Button 0
            '4': ('button', 3, 1.0),  # Button 0
        }

        # 按键状态字典
        key_state = {key: False for key in key_mapping.keys()}

        def on_press(key):
            try:
                key_char = key.char
                if key_char in key_mapping:
                    key_state[key_char] = True
                    self._update_action(key_mapping, key_state)
            except AttributeError:
                pass

        def on_release(key):
            try:
                key_char = key.char
                if key_char in key_mapping:
                    key_state[key_char] = False
                    self._update_action(key_mapping, key_state)
            except AttributeError:
                pass

        # 启动键盘监听器
        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.start()
        listener.join()

    def _update_action(self, key_mapping, key_state):
        action = [0.0] * 12
        buttons = [0, 0, 0, 0]

        for key, value in key_state.items():
            if value:  # 如果按键被按下
                mapping = key_mapping[key]
                if mapping[0] == 'button':  # 处理按钮
                    buttons[mapping[1]] = mapping[2]
                else:  # 处理动作
                    # scale the unit direction by the configured step size
                    action[mapping[0]] = mapping[1] * self.step_size

        # 更新共享状态
        self.latest_data["action"] = action
        self.latest_data["buttons"] = buttons

    def get_action(self) -> List[float]:
        buttons = self.latest_data["buttons"]
        # print(self.latest_data["action"])
        return self.latest_data["action"], buttons

    def get_buttons(self) -> List[int]:
        return self.latest_data["buttons"]