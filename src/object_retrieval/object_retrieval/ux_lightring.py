from __future__ import annotations

from typing import Tuple

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_services_default
from std_msgs.msg import String
from irobot_create_msgs.msg import LightringLeds

def qos(): return qos_profile_services_default

class UserExperienceNode(Node):
    """Node for user experience lighting control."""

    LIGHTRING_NUM_LEDS = 6
    LED_UPDATE_INTERVAL = 0.5
        
    def __init__(self) -> None:
        super().__init__("object_retrieval_ux")

        # Publishers
        self._lightring_pub = self.create_publisher(LightringLeds, "/cmd_lightring", qos())

        # Subscriptions
        self._mode_sub = self.create_subscription(String, "/ux/lightring_mode", self._on_mode, qos())

        # Initialize lightring state
        self._lightring_mode = "off"
        self._lightring_color = (0, 0, 0)
        self._lightring_step = 0
        self._on_mode(String(data="off"))

        self.get_logger().info("UX lightring node initialization complete")
        self._lightring_timer = self.create_timer(0.5, self._update_lightring)

    def _on_mode(self, msg: String) -> None:
        """Handle lightring mode changes."""
        command = msg.data.strip().lower()
        if not command:
            self.get_logger().info("Received empty lightring mode command, ignoring")
            return

        self.get_logger().debug(f"Lightring mode command received on /ux/lightring_mode: '{command}'")

        if command == "off":
            self._lightring_mode = "off"
            self._lightring_color = self._color_name_to_rgb("off")
            self.get_logger().info(f"Applying 'off' mode - turning all LEDs off (RGB: {self._lightring_color})")           

        elif command.startswith("solid:"):
            color_name = command.split(":", 1)[1]
            self._lightring_mode = "solid"
            self._lightring_color = self._color_name_to_rgb(color_name)
            self.get_logger().info(f"Applying 'solid' mode with color '{color_name}' (RGB: {self._lightring_color})")

        elif command.startswith("blink:"):
            parts = command.split(":", 1)
            if len(parts) != 2 or not parts[1] or ":" in parts[1]:
                raise ValueError("Blink command format: blink:<color>")

            color_name = parts[1]
            self._lightring_mode = "blink"
            self._lightring_color = self._color_name_to_rgb(color_name)
            self.get_logger().info(f"Applying 'blink' mode with color '{color_name}' (RGB: {self._lightring_color})")
            return

        elif command.startswith("spin:"):
            parts = command.split(":", 1)
            if len(parts) != 2 or not parts[1] or ":" in parts[1]:
                raise ValueError("Spin command format: spin:<color>")

            color_name = parts[1]
            self._lightring_mode = "spin"
            self._lightring_color = self._color_name_to_rgb(color_name)
            self.get_logger().info(f"Applying 'spin' mode with color '{color_name}' (RGB: {self._lightring_color})")
            return

        else: 
            raise ValueError(f"Unknown lightring mode command: '{command}'")

    # -------------------------------------------------------------- Lightring --
    def _update_lightring(self) -> None:
        """Update the lightring based on the current mode and step."""
        msg = LightringLeds()
        msg.override_system = True
        msg.header.stamp = self.get_clock().now().to_msg()

        # All lights off
        if self._lightring_mode == "off" or (self._lightring_mode == "blink" and self._lightring_step % 2 == 0):
            for led in msg.leds:
                led.red = 0
                led.green = 0
                led.blue = 0
        # All lights on
        elif self._lightring_mode == "solid" or (self._lightring_mode == "blink" and self._lightring_step % 2 == 1):   
            r, g, b = self._lightring_color
            for led in msg.leds:
                led.red = r
                led.green = g
                led.blue = b
        # 1 light on, 5 lights off
        elif self._lightring_mode == "spin":
            r, g, b = self._lightring_color
            for i, led in enumerate(msg.leds):
                if i == self._lightring_step % self.LIGHTRING_NUM_LEDS:
                    led.red = r
                    led.green = g
                    led.blue = b    
                else:
                    led.red = 0
                    led.green = 0
                    led.blue = 0

        self.get_logger().debug(f"Publishing lightring message: {msg}")
        self._lightring_pub.publish(msg)
        self._lightring_step = (self._lightring_step + 1) % self.LIGHTRING_NUM_LEDS

    def _color_name_to_rgb(self, color_name: str) -> Tuple[int, int, int]:
        color_map = {
            "red": (255, 0, 0),
            "blue": (0, 0, 255),
            "white": (255, 255, 255),
            "green": (0, 255, 0),
            "yellow": (255, 255, 0),
            "orange": (255, 165, 0),
            "purple": (128, 0, 128),
            "pink": (255, 192, 203),
            "cyan": (0, 255, 255),
            "amber": (255, 191, 0),
            "grey": (128, 128, 128),
            "off": (0, 0, 0),
        }
        if color_name not in color_map:
            raise ValueError(f"Unknown color '{color_name}'")
        return color_map[color_name]


def main() -> None:
    rclpy.init()
    node = UserExperienceNode()
    try:
        rclpy.spin(node)
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

