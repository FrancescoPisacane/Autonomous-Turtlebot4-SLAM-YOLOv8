## Presentation

The presentation can be found at https://www.canva.com/design/DAG7qtSsgzA/b7HLTEUL9pqXNjmxWHbzfg/edit?utm_content=DAG7qtSsgzA&utm_campaign=designshare&utm_medium=link2&utm_source=sharebutton

## Introduction

The goal of this project is to develop an autonomous mobile robot based on the Turtlebot 4 platform that can explore an unknown, indoor environment to search for and identify pre-placed target objects. The target objects will be coloured balls (blue, red, grey). 

The robot starts by asking a person to show it one of these predefined objects. It will detect one of these objects and communicate to show it clearly. Once detected, it tells the person to start hiding the object and start a countdown. When the countdown is complete, the robot will start searching. 

It enters the exploration phase to systematically cover the area. It will use Simultaneous Localization and Mapping and safely navigate unknown space, navigating to the gray areas of the map. Upon detecting a target object using its onboard camera, the robot will halt its exploration pattern, calculate a path using the depth sensor to approach the object, and confirm its findings. The final phase involves the robot marking the object's location or indicating its findings via a visual or auditory signal to the user.  

Components used:
- Sensing
- Localization
- Navigation
- Autonomous decision making

## Nodes

### 1) game.py (Game Master)

* Main node that manages the finite state machine of the game (Greeting → Demo → Countdown → Exploration → Approach → Report).
* Coordinates all other nodes by changing the game state.

**Subscribes:**

* `/camera/nn/spatial_detections` (Detection3DArray): Ball detections from the camera (neural network).
* `/game/approach_goal_reached` (Bool): Confirmation from the Explorer node that the robot reached the ball.
* `/game/speech_cmd` (String): Parsed voice commands (e.g. `"start_game"`, `"pause"`).

**Publishes:**

* `/game/state` (GameState): Current game state (e.g. EXPLORING, APPROACHING).
* `/ux/say` (String): Text for the robot to speak.
* `/ux/lightring_mode` (String): LED commands (e.g. `"spin:red"`).

---

### 2) audio_capture.py

* Reads raw audio data from the PC microphone using the `sounddevice` library and packages it into ROS messages.

**Subscribes:**

* None (hardware input).

**Publishes:**

* `/audio/raw` (Audio): Raw audio stream.

---

### 3) speech_recognizer.py (Ears)

* Listens to raw audio and uses the Whisper model to transcribe speech into text.

**Subscribes:**

* `/audio/raw` (Audio): Audio from the microphone.

**Publishes:**

* `/speech/transcript` (String): Transcribed text (e.g. `"I want to play"`).

---

### 4) hide_and_seek_logic.py (Command Interpreter)

* Simple natural language parser. Converts transcribed speech into normalized game commands using keyword matching.

**Subscribes:**

* `/speech/transcript` (String): Transcribed speech.

**Publishes:**

* `/game/speech_cmd` (String): Normalized command (e.g. `"start_game"`).

---

### 5) ux_speech.py (Mouth)

* Receives text and uses a text-to-speech engine (`pyttsx3`) to speak through the robot speakers.

**Subscribes:**

* `/ux/say` (String): Text to pronounce.

**Publishes:**

* None (audio hardware output).

---

### 6) ux_lightring.py (Facial Expressions)

* Translates abstract LED commands into low-level LED driver messages for the robot.

**Subscribes:**

* `/ux/lightring_mode` (String): Requested LED mode (e.g. `"blink:red"`).

**Publishes:**

* `/cmd_lightring` (LightringLeds): Hardware-specific LED commands.

---

### 7) frontier_explorer.py (Autonomous Exploration and Navigation)

**Subscribes:**

* `/map` (OccupancyGrid): Map from SLAM with obstacles and unknown areas.
* `/global_costmap/costmap` (OccupancyGrid): Nav2 global costmap for obstacle inflation and safety checks.
* `/game/state` (GameState): Game state and target pose (ball position).

**Publishes:**

* `/game/approach_goal_reached` (Bool): Trigger indicating the robot reached the approach position near the ball.
* `/viewed_map` (OccupancyGrid): Map of areas observed by the camera (for RViz debugging).
* `/visualization_marker` (Marker): Red sphere marker showing the ball or current target in RViz.
* `/game/target_in_map` (PoseStamped): Target pose transformed into the map frame.

---