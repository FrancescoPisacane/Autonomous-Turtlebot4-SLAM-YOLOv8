from __future__ import annotations

import queue
import threading

import pyttsx3
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_services_default
from std_msgs.msg import String


class UserSpeechNode(Node):
    """Node dedicated to handling speech playback."""

    def __init__(self) -> None:
        super().__init__("object_retrieval_ux_speech")

        self._say_sub = self.create_subscription(String, "/ux/say", self._on_say, qos_profile_services_default)

        self._engine = pyttsx3.init()
        self._engine.setProperty("rate", 150)
        self._engine.setProperty("volume", 0.9)

        voices = self._engine.getProperty("voices")
        english_voice = None
        for voice in voices:
            if hasattr(voice, "languages") and any("en" in lang.lower() for lang in voice.languages):
                english_voice = voice.id
                break
            if "en" in voice.name.lower() or "english" in voice.name.lower():
                english_voice = voice.id
                break
        if english_voice:
            self._engine.setProperty("voice", english_voice)

        self._queue: "queue.Queue[str]" = queue.Queue()
        self._stop_event = threading.Event()
        self._sentinel = object()
        self._worker_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self._worker_thread.start()

        self.get_logger().info("Speech node initialized")

    def _on_say(self, msg: String) -> None:
        sentence = msg.data.strip()
        if not sentence:
            self.get_logger().debug("Received empty speech message, ignoring")
            return

        self.get_logger().info(f"[TTS Queue] {sentence}")
        self._queue.put(sentence)

    def _speech_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                sentence = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if sentence is self._sentinel:
                break

            try:
                self._engine.say(sentence)
                self._engine.runAndWait()
            except Exception as exc:
                self.get_logger().error(f"TTS playback error: {exc}")
            finally:
                self._queue.task_done()

    def destroy_node(self) -> bool:
        self._stop_event.set()
        self._queue.put(self._sentinel)
        if self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self._engine.stop()
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = UserSpeechNode()
    try:
        rclpy.spin(node)
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()


