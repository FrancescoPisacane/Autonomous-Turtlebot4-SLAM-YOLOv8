import rclpy
from rclpy.node import Node
from object_msgs.msg import Audio
import sounddevice as sd
import numpy as np


class AudioCaptureNode(Node):
    """Node that captures audio from microphone and publishes it to /audio/raw."""

    def __init__(self):
        super().__init__('audio_capture')
        
        # Audio parameters
        self.sample_rate = 16000
        self.chunk_size = int(self.sample_rate * 2.5)  # 1 second chunks
        self.channels = 1  # Mono
        
        # List available audio devices
        try:
            devices = sd.query_devices()
            self.get_logger().info("Available audio devices:")
            for i, device in enumerate(devices):
                if device['max_input_channels'] > 0:
                    self.get_logger().info(f"  [{i}] {device['name']} - {device['max_input_channels']} input channels")
        except Exception as e:
            self.get_logger().error(f"Error querying audio devices: {e}")
        
        # Publisher
        self.pub = self.create_publisher(Audio, '/audio/raw', 10)
        
        # Configure sounddevice
        sd.default.samplerate = self.sample_rate
        sd.default.channels = self.channels

        working_device = 5
        try:
            device_info = sd.query_devices(working_device)
            if device_info['max_input_channels'] > 0:
                sd.default.device = working_device
                self.get_logger().info(f"Using audio device [{working_device}]: {device_info['name']}")
            else:
                self.get_logger().warn(f"Device {working_device} is not an input device, using default")
        except Exception as e:
            self.get_logger().warn(f"Could not set device {working_device}, using default: {e}")
        
        # Try to start audio stream
        try:
            self.stream = sd.InputStream(
                callback=self._audio_callback,
                blocksize=self.chunk_size,
                dtype=np.float32
            )
            
            self.stream.start()
            self.get_logger().info(f"✓ Audio capture started: {self.sample_rate}Hz, {self.channels} channel(s)")
            self.get_logger().info("✓ Publishing audio to /audio/raw")
            self.get_logger().info(f"✓ Using device: {sd.query_devices(sd.default.device[0])['name']}")
        except Exception as e:
            self.get_logger().error(f"✗ Failed to start audio capture: {e}")
            self.get_logger().error("Make sure PortAudio is installed: sudo apt-get install portaudio19-dev")
            self.get_logger().error("And that your microphone is connected and has proper permissions")
            raise

    def _audio_callback(self, indata, frames, time, status):
        """Callback for audio stream - converts to ROS Audio message."""
        if status:
            self.get_logger().warn(f"Audio stream status: {status}")
        
        # Check audio level for debugging
        audio_level = np.abs(indata).mean()
        if audio_level > 0.001:  # Only log if there's some audio
            self.get_logger().debug(f"Audio level: {audio_level:.4f}, frames: {frames}")
        
        audio_int16 = (indata * 32767).astype(np.int16)
        
        msg = Audio()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "microphone"
        msg.sample_rate = self.sample_rate
        msg.format = "S16LE"
        msg.channels = self.channels

        msg.data = audio_int16.tobytes()
        
        self.pub.publish(msg)

    def destroy_node(self):
        """Clean up audio stream on shutdown."""
        if hasattr(self, 'stream'):
            self.stream.stop()
            self.stream.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = AudioCaptureNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

