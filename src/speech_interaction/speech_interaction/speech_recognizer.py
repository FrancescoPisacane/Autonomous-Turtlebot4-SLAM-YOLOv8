import rclpy
from rclpy.node import Node
from object_msgs.msg import Audio
from std_msgs.msg import String
import numpy as np
import whisper
from collections import deque
import threading


class SpeechRecognizerNode(Node):
    """Node that performs speech-to-text using Whisper model."""

    def __init__(self):
        super().__init__('speech_recognizer')
        
        # Audio parameters
        self.sample_rate = 16000
        self.buffer_duration = 2.5
        self.buffer_size = int(self.sample_rate * self.buffer_duration)
        
        # Audio buffer
        self.audio_buffer = deque(maxlen=self.buffer_size)
        self.buffer_lock = threading.Lock()
        
        # Whisper model
        self.get_logger().info("Loading Whisper model (this may take a moment)...")
        self.model = whisper.load_model("base")
        self.get_logger().info("Whisper model loaded successfully")
        
        # Subscriber and publisher
        self.sub = self.create_subscription(Audio, '/audio/raw', self._on_audio, 10)
        self.pub = self.create_publisher(String, '/speech/transcript', 10)
        
        # Processing state
        self.last_transcription_time = self.get_clock().now()
        self.min_transcription_interval = 1.0  # Minimum seconds between transcriptions
        
        self.get_logger().info("Speech recognizer ready, listening on /audio/raw")

    def _on_audio(self, msg: Audio):
        """Callback when audio data is received."""
        if msg.sample_rate != self.sample_rate:
            self.get_logger().warn(
                f"Sample rate mismatch: expected {self.sample_rate}, got {msg.sample_rate}"
            )
            return
        
        # Convert bytes to numpy array
        if len(msg.data) % 2 != 0:
            self.get_logger().warn("Audio data length is not even, skipping chunk")
            return
        
        audio_data = np.frombuffer(msg.data, dtype=np.int16).astype(np.float32) / 32768.0
        
        audio_level = np.abs(audio_data).mean()
        if audio_level > 0.01:
            self.get_logger().debug(f"Received audio chunk: {len(audio_data)} samples, level: {audio_level:.4f}")
        
        # Add to buffer
        with self.buffer_lock:
            self.audio_buffer.extend(audio_data)
            buffer_len = len(self.audio_buffer)
            
            # Check if we have enough data and enough time has passed
            current_time = self.get_clock().now()
            time_since_last = (current_time - self.last_transcription_time).nanoseconds / 1e9
            
            if buffer_len >= self.buffer_size and time_since_last >= self.min_transcription_interval:
                # Process audio
                audio_array = np.array(list(self.audio_buffer))
                self.audio_buffer.clear()
                self.last_transcription_time = current_time
                
                self.get_logger().info(f"Processing audio chunk: {len(audio_array)} samples")
                threading.Thread(target=self._process_audio, args=(audio_array,), daemon=True).start()
            elif buffer_len >= self.buffer_size:
                self.get_logger().debug(f"Buffer full but waiting: {time_since_last:.2f}s since last transcription")

    def _process_audio(self, audio_array: np.ndarray):
        """Process audio chunk with Whisper."""
        try:
            # Check audio level
            audio_level = np.abs(audio_array).mean()
            self.get_logger().info(f"Processing audio: {len(audio_array)} samples, level: {audio_level:.4f}")
            
            # Transcribe
            self.get_logger().info("Calling Whisper transcribe...")
            result = self.model.transcribe(
                audio_array,
                fp16=False,
                language="en",
                task="transcribe"
            )
            
            text = result["text"].strip()
            self.get_logger().info(f"Whisper result: '{text}' (raw)")
            
            # Only publish if we got meaningful text
            if text and len(text) > 1:
                self.get_logger().info(f"✓ Transcribed: '{text}'")
                
                msg = String()
                msg.data = text
                self.pub.publish(msg)
                self.get_logger().info(f"Published to /speech/transcript")
            else:
                self.get_logger().warn(f"No speech detected in audio chunk (text: '{text}', length: {len(text)})")
                
        except Exception as e:
            self.get_logger().error(f"Error processing audio: {e}", exc_info=True)


def main(args=None):
    rclpy.init(args=args)
    node = SpeechRecognizerNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

