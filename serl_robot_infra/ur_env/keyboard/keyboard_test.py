""" Test the spacemouse output. """
import time
import numpy as np
from ur_env.keyboard.keyboard_expert import DualKeyboardExpert


def test_keyboard():
    keyboard0 = DualKeyboardExpert()
    with np.printoptions(precision=3, suppress=True):
        while True:
            action, buttons= keyboard0.get_action()
            print(f"keyboard action: {action}, buttons: {buttons}")
            time.sleep(0.1)


def main():
    """Call spacemouse test."""
    test_keyboard()


if __name__ == "__main__":
    main()
