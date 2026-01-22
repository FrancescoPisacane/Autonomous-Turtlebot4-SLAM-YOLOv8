"""Voice-guided hide-and-seek game for color-ball retrieval.

This module implements a ROS 2 node that orchestrates a hide-and-seek game where
a robot searches for a colored ball. The game follows these phases:

    1. IDLE/GREETING: Robot waits for user interaction to start the game
    2. DEMO_SEARCH: Robot scans for the ball to identify its color
    3. DEMO_CONFIRM: Robot confirms the detected color is stable
    4. COUNTDOWN: User hides the ball while robot counts down
    5. EXPLORING: Robot autonomously searches for the hidden ball
    6. APPROACHING: Robot moves toward a confident detection
    7. VERIFYING: Robot re-acquires the ball if lost during approach
    8. VICTORY: Robot announces success and plays victory sound

The node integrates with:
    - Vision system: Receives 3D object detections from camera
    - Navigation: Commands autonomous exploration and approach
    - UX system: Controls light ring and text-to-speech output
    
Topics:
    Subscribes to:
        /camera/nn/spatial_detections (Detection3DArray): Ball detections
        /game/approach_goal_reached (Bool): Navigation goal status
    
    Publishes to:
        /ux/lightring_mode (String): Light ring visual commands
        /ux/say (String): Text-to-speech messages
        /game/state (GameStateMsg): Current game state with target pose
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional, List
from num2words import num2words
import time
import random

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_services_default
from std_msgs.msg import String, Bool
from vision_msgs.msg import Detection3DArray, Detection3D, ObjectHypothesisWithPose
from geometry_msgs.msg import Pose, Point
from object_msgs.msg import GameState as GameStateMsg


@dataclass
class BallDetection:
    """Lightweight representation of a detected ball.
    
    This class encapsulates ball detection information from the vision system,
    simplifying the interface between the detector output and game logic.
    
    Attributes:
        color (str): Color of the detected ball ('red', 'blue', or 'grey')
        score (float): Detection confidence score (0.0 to 1.0)
        position (Pose): 3D position and orientation of the ball in camera frame
    """
    color: str
    score: float
    position: Pose


class GameState(Enum):
    """Enumerates the sequential phases of the hide-and-seek game.
    
    The game progresses through these states in a defined order, with some
    states allowing transitions back to earlier states in case of errors.
    
    State Transitions:
        IDLE -> GREETING (on startup)
        GREETING -> DEMO_SEARCH (on user command or button press)
        DEMO_SEARCH -> DEMO_CONFIRM (when ball detected)
        DEMO_CONFIRM -> COUNTDOWN (when color confirmed)
        DEMO_CONFIRM -> DEMO_SEARCH (if ball lost)
        COUNTDOWN -> EXPLORING (when countdown completes)
        EXPLORING -> APPROACHING (when confident detection found)
        APPROACHING -> VERIFYING (if ball lost during approach)
        APPROACHING -> VICTORY (when navigation goal reached)
        VERIFYING -> APPROACHING (when ball re-acquired)
        VERIFYING -> EXPLORING (if timeout expires)
        VICTORY -> IDLE (after celebration)
    
    Attributes:
        IDLE: Inactive state, game has not started or has finished
        GREETING: Robot announces presence and waits for user to start game
        DEMO_SEARCH: Scanning for ball to determine target color
        DEMO_CONFIRM: Confirming detected color is stable before game start
        COUNTDOWN: Giving user time to hide the ball
        EXPLORING: Autonomously searching the environment for the ball
        APPROACHING: Moving toward a detected ball
        VERIFYING: Attempting to re-acquire ball after losing track
        VICTORY: Game completed successfully, celebrating and resetting
    """

    IDLE = 0
    GREETING = 1
    DEMO_SEARCH = 2
    DEMO_CONFIRM = 3
    COUNTDOWN = 4
    EXPLORING = 5
    APPROACHING = 6
    VERIFYING = 7
    VICTORY = 8


class GameLoopNode(Node):
    """ROS 2 node orchestrating the hide-and-seek game state machine.
    
    This node manages the complete game flow from initialization through victory,
    coordinating vision system input, navigation commands, and user feedback.
    
    Configuration Constants:
        LOOP_HZ (float): Main loop frequency in Hz (10.0)
        SPEECH_INTERVAL (float): Seconds between reminder announcements (15.0)
        MAX_DEPTH (float): Maximum detection distance in meters (2.5)
        DEMO_CONFIRM_DURATION (float): Seconds to confirm ball color (5.0)
        COUNTDOWN_DURATION (float): Seconds for countdown before search (10.0)
        EXPLORATION_CERTAINTY_THRESHOLD (float): Min confidence to approach (0.7)
        BALL_LOST_TIMEOUT (float): Seconds before entering VERIFYING (10.0)
        VERIFYING_TIMEOUT (float): Seconds in VERIFYING before EXPLORING (15.0)
        VICTORY_SOUND_PATH (str): Path to audio file played on victory
    
    State Variables:
        _state: Current game state
        _target_color: Color of ball to find ('red', 'blue', or 'grey')
        _detections: Most recent ball detections from vision system
        _approach_candidate: Ball currently being approached
        _is_paused: Whether game is paused (not currently used)
    
    Timing Variables:
        _state_enter_time: ROS time when current state was entered
        _game_start_time: ROS time when countdown completed
        _last_target_detection_time: ROS time of last target sighting
        _last_speech_time: ROS time of last speech announcement
    """

    # Timing and thresholds
    LOOP_HZ = 10.0  # Main loop frequency
    SPEECH_INTERVAL = 15.0  # Seconds between reminder messages
    MAX_DEPTH = 2.5  # Maximum valid detection distance (meters)
    DEMO_CONFIRM_DURATION = 5.0  # Ball color confirmation time (seconds)
    COUNTDOWN_DURATION = 10.0  # Countdown before exploration begins (seconds)
    EXPLORATION_CERTAINTY_THRESHOLD = 0.7  # Minimum confidence to approach
    BALL_LOST_TIMEOUT = 10.0  # Time before entering VERIFYING state (seconds)
    VERIFYING_TIMEOUT = 15.0  # Time in VERIFYING before returning to EXPLORING (seconds)
    VICTORY_SOUND_PATH = "/home/ubuntu/audio.mp3"  # Victory celebration audio file
    
    def __init__(self) -> None:
        """Initialize the game node with ROS publishers, subscribers, and state.
        
        Sets up communication with the vision system, navigation stack, and UX
        components. Initializes the state machine in GREETING state and announces
        readiness to play.
        
        Publishers Created:
            /ux/lightring_mode: Commands for robot's light ring display
            /ux/say: Text-to-speech synthesis requests
            /game/state: Current game state and target pose for navigation
        
        Subscribers Created:
            /camera/nn/spatial_detections: Ball detection messages
            /game/approach_goal_reached: Navigation goal completion status
        """
        super().__init__("object_retrieval_game")

        # Publishers
        self._ux_pub = self.create_publisher(String, "/ux/lightring_mode", qos_profile_services_default)
        self._ux_say_pub = self.create_publisher(String, "/ux/say", qos_profile_services_default)
        self._explorer_pub = self.create_publisher(GameStateMsg, "/game/state", qos_profile_services_default)

        # Subscriptions
        self.create_subscription(Detection3DArray, "/camera/nn/spatial_detections", self._on_detections, qos_profile_services_default)
        self.create_subscription(Bool, "/game/approach_goal_reached", self._on_approach_goal_reached, qos_profile_services_default

        # Game state
        self._state = GameState.IDLE
        self._state_enter_time = self._now()
        self._countdown_remaining: Optional[float] = None
        self._game_start_time: Optional[float] = None

        self._target_color = None
        self._detections: List[BallDetection] = []
        self._approach_candidate: Optional[BallDetection] = None
        self._last_target_detection_time: Optional[float] = None
        self._last_speech_time: Optional[float] = None
        self._last_detection_header_stamp = None  # Store Time message from detection header
        
        # Pause state
        self._is_paused = False
        self._state_before_pause: Optional[GameState] = None

        self._loop_timer = self.create_timer(1.0 / self.LOOP_HZ, self._loop_step)

        self._announce("Hello! I have a game to play.")
        self._last_speech_time = self._now()
        self._set_state(GameState.GREETING)
    
    def _on_speech_cmd(self, msg: String) -> None:
        """Process voice commands from the speech recognition system.
        
        Handles commands to start the game, pause, and resume. Commands are
        context-sensitive based on the current game state.
        
        Args:
            msg: String message containing the command ('start_game', 'pause', 'resume')
        
        Supported Commands:
            - 'start_game': Begins a new game from GREETING state
            - 'pause': Pauses active game (not available in IDLE/GREETING/DEMO_SEARCH)
            - 'resume': Resumes a paused game
        """
        command = msg.data.strip().lower()
        self.get_logger().debug(f"Received speech command: {command}")
        
        if command == "start_game":
            if self._state == GameState.GREETING:
                self._announce("Yes! I want to play hide and seek. Please show me the ball I need to find.")
                self._set_state(GameState.DEMO_SEARCH)
        elif command == "pause":
            if self._state in [GameState.IDLE, GameState.GREETING]:
                self._announce("There's no game to pause yet. Say 'hide and seek' to start playing!")
            elif self._state == GameState.DEMO_SEARCH:
                self._announce("I'm waiting for you to show me the ball. There's nothing to pause yet.")
            elif not self._is_paused and self._state not in [GameState.IDLE, GameState.GREETING, GameState.DEMO_SEARCH]:
                self._is_paused = True
                self._state_before_pause = self._state
                self._announce("Game paused.")
        elif command == "resume":
            if self._state in [GameState.IDLE, GameState.GREETING, GameState.DEMO_SEARCH]:
                self._announce("There's no game to resume. Say 'hide and seek' to start playing!")
            elif self._is_paused:
                self._is_paused = False
                if self._state_before_pause:
                    self._set_state(self._state_before_pause)
                self._announce("Resuming the game.")

    def _on_detections(self, msg: Detection3DArray) -> None:
        """Process incoming ball detections from the vision system.
        
        Converts vision system detections to simplified BallDetection objects,
        filters by maximum depth, and tracks when the target color was last seen.
        Updates the detection timestamp for accurate TF transforms.
        
        Args:
            msg: Detection3DArray containing all ball detections from current frame
        
        Side Effects:
            - Updates self._detections with filtered detection list
            - Updates self._last_target_detection_time if target color present
            - Updates self._last_detection_header_stamp for TF synchronization
        """
        parsed_detections: List[BallDetection] = []
        for detection in msg.detections:
            det = detection.results[0]
            parsed_detections.append(
                BallDetection(
                    color=self._class_id_to_color(det.hypothesis.class_id),
                    score=det.hypothesis.score,
                    position=det.pose
                )
            )

        self._detections = list(filter(lambda x: x.position.pose.position.z < self.MAX_DEPTH, parsed_detections))

        if self._target_color in [d.color for d in self._detections]:
            self._last_target_detection_time = self._now()
            self._last_detection_header_stamp = msg.header.stamp

        if self._detections:
            colors = ", ".join([detection.color for detection in self._detections if detection.color])
            scores = ", ".join([str(detection.score) for detection in self._detections if detection.score])
            self.get_logger().info(f"Detections received: {colors}, {scores}")
        else:
            self.get_logger().debug("Detections message received, but list was empty.")

    def _on_approach_goal_reached(self, msg: Bool) -> None:
        """Handle navigation goal completion callbacks.
        
        Transitions to VICTORY state when the navigation system reports successful
        arrival at the ball's location.
        
        Args:
            msg: Bool message indicating whether goal was reached (True) or failed (False)
        
        State Transitions:
            APPROACHING -> VICTORY (if msg.data is True)
        """
        self.get_logger().info(f"Navigation callback received, arrived: {msg.data}")
        if not msg.data:
            return
        
        if self._state == GameState.APPROACHING:
            self.get_logger().debug("Nav reports it has arrived at the target position")
            self._announce("I reached the ball.")
            self._set_state(GameState.VICTORY)

        # Start a new game
        if self._state == GameState.IDLE:
            self._announce("Lets start a new game! Please show me the ball I need to find.")
            self._set_state(GameState.DEMO_SEARCH)

        # If the ball scan fails, we manually set the target color to red and start the countdown
        elif self._state == GameState.DEMO_SEARCH:
            self._announce("Ball detection override, I will start the game looking for the red ball.")
            self._target_color = "red"
            self._set_state(GameState.COUNTDOWN)

    # -------------------------------------------------------------- Helper Methods --
    def _now(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def _state_elapsed_time(self) -> float:
        return self._now() - self._state_enter_time

    def _game_elapsed_time(self) -> int:
        return int(self._now() - self._game_start_time) if self._game_start_time else float("inf")

    def _detection_elapsed_time(self) -> float:
        return self._now() - self._last_target_detection_time if self._last_target_detection_time else float("inf")

    def _int_to_words(self, n: int) -> str:
        return num2words(n, lang='en')

    def _class_id_to_color(self, class_id: str) -> str:
        color_map = {"0": "red", "1": "blue", "2": "grey"}
        return color_map.get(class_id.strip())

    def _pick_best_detection(self, color: Optional[str] = None) -> Optional[BallDetection]:
        """Select highest-confidence detection from current detections.
        
        Args:
            color: Filter by specific color, or None for any color
        
        Returns:
            BallDetection with highest score, or None if no matches found
        """
        candidates = [d for d in self._detections if d.color == color] if color else self._detections
        return max(candidates, key=lambda x: x.score) if candidates else None
    
    # -------------------------------------------------------------- Communication Methods --
    def _say_random_greeting(self) -> None:
        greetings = [
            "Hello! Are you still there?",
            "Hello! I have a game to play.",
            "Hello! I'm waiting for you to start the game.",
        ]
        self._announce(random.choice(greetings))

    def _say_random_message(self) -> None:
        """Announce a random search message during EXPLORING state.
        
        Provides variety in robot commentary while searching to make the
        game more engaging and entertaining.
        
        Side Effects:
            - Publishes TTS message
            - Blocks for speech duration
        """
        messages = [
            "I'm looking for the ball, surely it will not take me long to find it.",
            "Searching for the hidden ball. I hope you picked a good hiding spot!",
            "Exploring the room for clues. I will find the ball!",
            "Scanning my surroundings... where could the ball be?",
            "I'm on the lookout for the ball. This is exciting!",
        ]
        self._announce(random.choice(messages))

    def _announce(self, text: str) -> None:
        """Speak text via text-to-speech system with automatic timing.
        
        Publishes the message and blocks for estimated speech duration to ensure
        messages don't overlap and user has time to hear each announcement.
        
        Args:
            text: Message to speak via TTS
        
        Timing:
            Estimates ~2.5 words per second, minimum 1 second delay
        
        Side Effects:
            - Publishes to /ux/say topic
            - Blocks current thread for speech duration
        """
        self._ux_say_pub.publish(String(data=text))
        time.sleep(max(1.0, len(text.split()) / 2.5))
    
    def _play_audio_file(self, file_path: str) -> None:
        """Play a pre-recorded audio file through the UX system.
        
        Used for playing victory sound effects or other non-TTS audio.
        Sends a special command format to distinguish from TTS requests.
        
        Args:
            file_path: Absolute path to audio file (e.g., '/home/ubuntu/audio.mp3')
        
        Side Effects:
            - Publishes 'PLAY_FILE:<path>' to /ux/say topic
            - Blocks for 5 seconds to allow playback
        """
        if not file_path:
            self.get_logger().warn("No audio file path provided")
            return
        # Use special prefix to indicate this is an audio file, not TTS
        self._ux_say_pub.publish(String(data=f"PLAY_FILE:{file_path}"))
        # Estimate playback time (default to 5 seconds if unknown)
        # For more accurate timing, you could parse the file metadata
        time.sleep(5.0)  # Give it time to start playing

    def _light(self, command: str) -> None:
        """Control the robot's LED light ring display.
        
        Updates the visual feedback display to match the current game state.
        
        Args:
            command: Light ring command string (format: '<mode>:<color>')
                     Examples: 'solid:red', 'blink:blue', 'spin:grey', 'rainbow'
        
        Side Effects:
            - Publishes to /ux/lightring_mode topic
        """
        self._ux_pub.publish(String(data=command))

    def _publish_game_state(self, state: GameState, target: Optional[BallDetection] = None) -> None:
        """Broadcast current game state to navigation and other systems.
        
        Publishes the current state and target ball pose to enable the navigation
        system to plan appropriate actions (exploration, approach, etc.).
        
        Args:
            state: Current game state
            target: Ball to approach (if in APPROACHING state), None otherwise
        
        Side Effects:
            - Publishes GameStateMsg to /game/state topic
            - Message includes synchronized timestamp from detection for TF accuracy
        """
        msg = GameStateMsg()
        msg.state = int(state.value)
        
        # Set header with detection timestamp for accurate TF transforms
        if self._last_detection_header_stamp:
            msg.header.stamp = self._last_detection_header_stamp
            self.get_logger().info(f"Using detection timestamp: {self._last_detection_header_stamp}")
        else:
            # Fallback to current time if no detection timestamp available
            msg.header.stamp = self.get_clock().now().to_msg()
        
        if target and target.position:
            msg.pose = self._clone_pose(target.position)
        else:
            msg.pose = Pose()
            msg.pose.orientation.w = 1.0
        self._explorer_pub.publish(msg)

    def _clone_pose(self, source: Pose) -> Pose:
        """Create a deep copy of a Pose message.
        
        Creates an independent copy to prevent downstream subscribers from
        inadvertently modifying shared pose data.
        
        Args:
            source: Pose to copy (typically from a PoseWithCovariance)
        
        Returns:
            Pose: New Pose object with copied position and orientation
        
        Note:
            Uses getattr with defaults to handle potentially missing fields
        """
        pose = Pose()
        pose.position.x = getattr(source.pose.position, "x", 0.0)
        pose.position.y = getattr(source.pose.position, "y", 0.0)
        pose.position.z = getattr(source.pose.position, "z", 0.0)
        pose.orientation.x = getattr(source.pose.orientation, "x", 0.0)
        pose.orientation.y = getattr(source.pose.orientation, "y", 0.0)
        pose.orientation.z = getattr(source.pose.orientation, "z", 0.0)
        pose.orientation.w = getattr(source.pose.orientation, "w", 1.0)
        return pose

    # -------------------------------------------------------------- State Management --
    def _set_state(self, new_state: GameState) -> None:
        """Transition to a new game state with associated visual/audio feedback.
        
        Handles all state transitions, updating light ring displays and resetting
        state-specific variables. Prevents redundant transitions to the same state.
        
        Args:
            new_state: Target state to transition to
        
        Side Effects:
            - Updates light ring display via _light()
            - Resets countdown timer when entering COUNTDOWN
            - Logs state transition
            - Updates self._state and self._state_enter_time
        
        Light Ring Behaviors by State:
            GREETING: Off
            DEMO_SEARCH: Blinking white
            DEMO_CONFIRM: Solid white
            COUNTDOWN: Blinking target color
            EXPLORING: Spinning target color
            APPROACHING: Blinking target color
            VERIFYING: Solid target color
            VICTORY: Rainbow animation
        """
        if new_state == self._state:
            return

        if new_state == GameState.GREETING:
            self._light("off")
            self._last_speech_time = None

        if new_state == GameState.DEMO_SEARCH:
            self._light(f"blink:white")

        if new_state == GameState.DEMO_CONFIRM:
            self._light(f"solid:white")

        if new_state == GameState.COUNTDOWN:
            self._countdown_remaining = self.COUNTDOWN_DURATION + 1
            self._light(f"blink:{self._target_color}")

        if new_state == GameState.EXPLORING:
            self._countdown_remaining = None
            self._light(f"spin:{self._target_color}")

        if new_state == GameState.APPROACHING:
            self._light(f"blink:{self._target_color}")

        if new_state == GameState.VERIFYING:
            self._light(f"solid:{self._target_color}")

        if new_state == GameState.VICTORY:
            self._light(f"rainbow")

        self.get_logger().info(f"State change: {self._state.name} -> {new_state.name}")

        # Update state
        self._state = new_state
        self._state_enter_time = self._now()

    # -------------------------------------------------------------- Main Loop --
    def _loop_step(self) -> None:
        """Execute one iteration of the game state machine.
        
        Called at LOOP_HZ frequency (10Hz). Dispatches to the appropriate state
        handler based on current state, then publishes updated game state.
        
        When paused, state handlers are skipped but game state is still published
        to maintain visibility for other systems.
        
        Side Effects:
            - Calls current state handler
            - Publishes game state to /game/state
        
        Note:
            This method should never block; long operations must be split across
            multiple loop iterations.
        """
        # Skip state handlers when paused
        if self._is_paused:
            return
        
        # Dispatch state handlers
        if self._state == GameState.GREETING:
            self._handle_greeting()
        elif self._state == GameState.DEMO_SEARCH:
            self._handle_demo_search()
        elif self._state == GameState.DEMO_CONFIRM:
            self._handle_demo_confirm()
        elif self._state == GameState.COUNTDOWN:
            self._handle_countdown()
        elif self._state == GameState.EXPLORING:
            self._handle_exploring()
        elif self._state == GameState.APPROACHING:
            self._handle_approaching()
        elif self._state == GameState.VERIFYING:
            self._handle_verifying()
        elif self._state == GameState.VICTORY:
            self._handle_victory()

        self._publish_game_state(self._state, self._approach_candidate if self._approach_candidate else None)

    # -------------------------------------------------------------- State Handlers --
    def _handle_greeting(self) -> None:
        """Handle GREETING state: Wait for user to initiate game.
        
        Periodically announces greeting messages to engage user and indicate
        readiness to play. Waits for voice command or button press to begin.
        
        Transitions:
            -> DEMO_SEARCH (via _on_speech_cmd)
        
        Side Effects:
            - Announces random greeting every SPEECH_INTERVAL seconds
            - Updates _last_speech_time
        """
        now = self._now()
        if self._last_speech_time is None or (now - self._last_speech_time) >= self.SPEECH_INTERVAL:
            self._say_random_greeting()
            self._last_speech_time = now
    
    def _handle_demo_search(self) -> None:
        """Handle DEMO_SEARCH state: Scan for ball to identify target color.
        
        Waits for any ball detection to determine which color to search for.
        Once a ball is detected, selects the highest-confidence detection and
        transitions to confirmation phase.
        
        Transitions:
            -> DEMO_CONFIRM (when any ball detected)
        
        Side Effects:
            - Sets _target_color to detected ball color
            - Clears _detections list
            - Announces ball sighting
        """
        if self._detections:
            best_detection = self._pick_best_detection()
            self._target_color = best_detection.color
            self._set_state(GameState.DEMO_CONFIRM)
            self._detections = []
            self._announce("I see a ball, hold it there for a few seconds.")

    def _handle_demo_confirm(self) -> None:
        """Handle DEMO_CONFIRM state: Verify detected ball color is stable.
        
        Waits for DEMO_CONFIRM_DURATION seconds while continuously checking that
        the target color remains visible. If the ball disappears, returns to
        DEMO_SEARCH. If stable, proceeds to countdown.
        
        Transitions:
            -> DEMO_SEARCH (if target color not in detections after duration)
            -> COUNTDOWN (if target color remains visible for full duration)
        
        Side Effects:
            - Announces confirmation success or failure
        
        Duration:
            DEMO_CONFIRM_DURATION seconds (default: 5.0)
        """  
        if self._target_color is None:
            return

        if self._state_elapsed_time() < self.DEMO_CONFIRM_DURATION:
            return 

        if self._target_color not in [d.color for d in self._detections]:
            self._set_state(GameState.DEMO_SEARCH)
            self._announce("I lost the ball, please show me the ball again.")
            return

        self._announce(f"Ball color confirmed, it is a {self._target_color} ball. Let's go!")
        self._set_state(GameState.COUNTDOWN)

    def _handle_countdown(self) -> None:
        """Handle COUNTDOWN state: Count down while user hides the ball.
        
        Announces each second of the countdown, giving the user time to hide
        the ball before the robot begins searching. Starts game timer when
        countdown completes.
        
        Transitions:
            -> EXPLORING (when countdown reaches 1)
            -> DEMO_SEARCH (if countdown_remaining becomes None)
        
        Side Effects:
            - Announces countdown numbers as words ("ten", "nine", etc.)
            - Sets _game_start_time when transitioning to EXPLORING
            - Updates _countdown_remaining each second
        
        Duration:
            COUNTDOWN_DURATION seconds (default: 10.0)
        """
        if self._countdown_remaining is None:
            self.get_logger().warn("Countdown remaining is None, returning to demo.")
            self._set_state(GameState.DEMO_SEARCH)
            return

        remaining = self.COUNTDOWN_DURATION - int(self._state_elapsed_time())
        if remaining < self._countdown_remaining:
            self._countdown_remaining = remaining
            self._announce(f"{self._int_to_words(remaining)}")
        
        if self._countdown_remaining <= 1:
            self._game_start_time = self._now()
            self._set_state(GameState.EXPLORING)
            self._announce("Let's go!")

    def _handle_exploring(self) -> None:
        """Handle EXPLORING state: Search autonomously for the hidden ball.
        
        Allows the navigation system to explore while monitoring for ball detections.
        Provides periodic verbal updates to maintain engagement. Transitions to
        approach when a sufficiently confident detection is found.
        
        Transitions:
            -> APPROACHING (when detection confidence >= EXPLORATION_CERTAINTY_THRESHOLD)
            -> DEMO_SEARCH (if _target_color is None)
        
        Side Effects:
            - Announces random search messages every SPEECH_INTERVAL seconds
            - Sets _approach_candidate when confident detection found
            - Updates _last_speech_time
        
        Detection Threshold:
            EXPLORATION_CERTAINTY_THRESHOLD (default: 0.7)
        """
        if self._target_color is None:
            self._set_state(GameState.DEMO_SEARCH)
            self.get_logger().warn("Exploring without a target color, returning to demo.")
            return

        if self._last_speech_time is None or (self._now() - self._last_speech_time) >= self.SPEECH_INTERVAL:
            self._say_random_message()
            self._last_speech_time = self._now()

        if not self._detections:
            return

        candidate = self._pick_best_detection(self._target_color)
        if candidate is None:
            return

        certainty = candidate.score or 0.0
        if certainty >= self.EXPLORATION_CERTAINTY_THRESHOLD:
            self._approach_candidate = candidate
            self._announce(f"I think I see a {candidate.color} ball.")
            self._set_state(GameState.APPROACHING)

    def _handle_approaching(self) -> None:
        """Handle APPROACHING state: Navigate toward detected ball.
        
        Monitors whether the ball remains visible while the navigation system
        drives toward it. If ball tracking is lost for too long, transitions
        to verification mode to attempt re-acquisition.
        
        Transitions:
            -> VERIFYING (if target not seen for BALL_LOST_TIMEOUT seconds)
            -> VICTORY (via _on_approach_goal_reached callback)
            -> DEMO_SEARCH (if _target_color is None)
        
        Side Effects:
            - Clears _approach_candidate if ball lost
            - Announces ball loss
        
        Timeout:
            BALL_LOST_TIMEOUT seconds (default: 10.0)
        """
        if self._target_color is None:
            self.get_logger().warn("Approaching without a target color, returning to demo.")
            self._set_state(GameState.DEMO_SEARCH)
            return

        # If we recently saw the target color keep approaching, otherwise fall back.
        if self._detection_elapsed_time() > self.BALL_LOST_TIMEOUT:
            self._approach_candidate = None
            self._set_state(GameState.VERIFYING)
            self._announce("Lost sight of the ball, correcting my approach.")

    def _handle_verifying(self) -> None:
        """Handle VERIFYING state: Attempt to re-acquire lost ball.
        
        Entered when ball tracking is lost during approach. Waits for the ball
        to reappear in the camera's field of view. If re-acquired, resumes
        approach. If timeout expires without detection, returns to exploration.
        
        Transitions:
            -> APPROACHING (when target detected again)
            -> EXPLORING (if VERIFYING_TIMEOUT expires without detection)
            -> DEMO_SEARCH (if _target_color is None)
        
        Side Effects:
            - Updates _approach_candidate when ball re-acquired
            - Clears _approach_candidate on timeout
            - Announces re-acquisition or timeout
        
        Timeout:
            VERIFYING_TIMEOUT seconds (default: 15.0)
        """
        if self._target_color is None:
            self.get_logger().warn("Verifying without a target color, returning to demo.")
            self._set_state(GameState.DEMO_SEARCH)
            return
        
        # If we've been verifying for too long without finding the ball, return to exploration
        if self._state_elapsed_time() > self.VERIFYING_TIMEOUT:
            self.get_logger().info(f"Verifying timeout ({self.VERIFYING_TIMEOUT}s) reached, returning to exploration.")
            self._approach_candidate = None
            self._set_state(GameState.EXPLORING)
            self._announce("Could not locate the ball. Resuming exploration.")
            return
        
        # Look for the target again; as soon as we see it, resume approaching.
        candidate = self._pick_best_detection(self._target_color)
        if candidate is None:
            # Still no sighting; stay in correction mode and let the navigator handle fallback.
            return

        self._approach_candidate = candidate
        self._set_state(GameState.APPROACHING)
        self._announce(f"I can see the {candidate.color} ball again, resuming approach.")

    def _handle_victory(self) -> None:
        """Handle VICTORY state: Celebrate successful ball retrieval.
        
        Announces game completion with elapsed time and plays victory sound
        effect in a loop. After celebration, returns to IDLE state ready
        for a new game.
        
        Transitions:
            -> IDLE (after announcement and victory sound complete)
        
        Side Effects:
            - Announces game completion with time
            - Plays VICTORY_SOUND_PATH audio file 10 times if configured
            - Logs victory celebration progress
        
        Duration:
            Variable based on speech and audio playback (~50-60 seconds with sound)
        
        Note:
            Victory sound requires UX system to support PLAY_FILE: commands
        """    
        self._announce(f"Game over! You are not very good at hiding the ball, it only took me {self._int_to_words(int(self._game_elapsed_time()))} seconds to find it, better luck next time!")
        
        # Play victory sound if configured (loop 10 times)
        if self.VICTORY_SOUND_PATH:
            self.get_logger().info(f"Playing victory sound 10 times: {self.VICTORY_SOUND_PATH}")
            for i in range(10):
                self.get_logger().info(f"Playing victory sound {i+1}/10")
                self._play_audio_file(self.VICTORY_SOUND_PATH)
                # Small pause between loops (except after the last one)
                if i < 9:
                    time.sleep(0.5)
        else:
            self.get_logger().info("Victory state reached, but no sound file configured")
            time.sleep(2.0)  # Brief pause before returning to idle
        
        self._set_state(GameState.IDLE)

# -------------------------------------------------------------- Entry Point --
def main() -> None:
    """Initialize ROS and run the game node.
    
    Entry point for the hide-and-seek game. Initializes the ROS 2 context,
    creates the game node, and spins until shutdown is requested.
    
    Usage:
        ros2 run object_retrieval game
    
    Cleanup:
        Ensures proper ROS shutdown even if interrupted
    
    Raises:
        May propagate exceptions from node initialization or execution
    """
    rclpy.init()
    node = GameLoopNode()
    try:
        rclpy.spin(node)
    finally:
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()