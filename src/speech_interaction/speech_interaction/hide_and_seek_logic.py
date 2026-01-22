import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class HideAndSeekLogicNode(Node):
    """Simple node that parses speech and publishes game commands."""

    def __init__(self):
        super().__init__('hide_and_seek_logic')
        
        # Subscribers and publishers
        self.transcript_sub = self.create_subscription(
            String, '/speech/transcript', self._on_transcript, 10
        )
        self.cmd_pub = self.create_publisher(String, '/game/speech_cmd', 10)
        
        self.get_logger().info("Speech command parser initialized")

    def _on_transcript(self, msg: String):
        """Handle transcribed speech from user and publish simple commands."""
        text = msg.data.lower().strip()
        self.get_logger().info(f"[User said] {text}")
        
        # Parse commands
        command = None
        # Check for play invitation
        has_play_words = any(word in text for word in ["play", "game", "want"])
        has_hide_seek = any(word in text for word in ["hide", "seek"])
        
        if has_hide_seek and (has_play_words or "hide" in text):
            command = "start_game"
        
        # Check for pause
        elif "pause" in text:
            command = "pause"
        
        # Check for resume
        elif "resume" in text or "continue" in text:
            command = "resume"
        
        # Publish command if found
        if command:
            self.get_logger().info(f"[Command] {command}")
            msg = String()
            msg.data = command
            self.cmd_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = HideAndSeekLogicNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
