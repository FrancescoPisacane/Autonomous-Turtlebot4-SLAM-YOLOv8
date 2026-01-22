import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Bool
from nav2_simple_commander.robot_navigator import BasicNavigator
from geometry_msgs.msg import PoseStamped, Pose
from object_msgs.msg import GameState
from visualization_msgs.msg import Marker
import numpy as np
from collections import deque
from math import atan2, cos, sin
import math
import random
from tf2_ros import Buffer, TransformListener
from tf2_geometry_msgs import do_transform_pose
from scipy.spatial.transform import Rotation as R
import time


# Grid cell values used by the occupancy grid
UNKNOWN = -1          # Cell has not been observed
FREE = 0              # Cell is free space
OBSERVED = 1          # Cell has been seen by the camera
OCCUPIED = 100        # Cell is occupied by an obstacle


# Exploration strategy selector: "closest", "farthest", or "ratio"
EXPLORATION_STRATEGY = "ratio"
# Enable exploration only within a bounded square area
LIMIT_AREA = True
# Side length of the exploration area in meters
LIMIT_SIZE_M = 7.5
# Maximum allowed time for a navigation goal before cancelling
GOAL_TIMEOUT_S = 60.0
# Safety buffer around obstacles when detecting frontiers (cells)
BUFFER_CELLS = 10
# Minimum number of cells for a valid frontier cluster
MIN_CLUSTER_CELLS = 5
# Margin from map borders where frontiers are ignored (cells)
BORDER_MARGIN_CELLS = 2
# Distance threshold to consider a goal reached (meters)
GOAL_TOLERANCE_M = 0.35
# Desired stopping distance from the target during approach (meters)
APPROACH_STANDOFF_M = 0.15


# Game state identifiers provided by the game controller
GAME_STATE_EXPLORING = 5
GAME_STATE_APPROACHING = 6
GAME_STATE_VERIFYING = 7
GAME_STATE_REPORTING = 8


# Camera perception range used for ray casting (meters)
FOV_RANGE_M = 2.5
# Horizontal field of view of the camera (degrees)
FOV_ANGLE_DEG = 40.0
# Angular resolution of ray casting (degrees)
RAY_STEP_DEG = 1.0


# Fraction of nearby free cells that must be unobserved to trigger a spin
VIEWED_MAP_SPIN_THRESHOLD = 0.2
# Minimum time between spin checks during navigation (seconds)
SPIN_CHECK_INTERVAL_S = 6.0
# Radius around the robot used for spin necessity checks (meters)
SPIN_CHECK_RANGE_M = 1.5


class FrontierExplorer(Node):
    """ROS2 node that performs frontier-based exploration with Nav2 support."""

    def __init__(self):
        """Initialize subscriptions, publishers, navigation, and internal state."""
        super().__init__('frontier_explorer')

        self.navigator = BasicNavigator()
        self.declare_parameter('enable_navigation', True)

        self.current_map = None
        self.viewed_map = None
        self.last_map_info = None

        self.map_sub = self.create_subscription(
            OccupancyGrid, '/map', self.map_callback, 1
        )

        self.global_costmap = None
        self.costmap_sub = self.create_subscription(
            OccupancyGrid, '/global_costmap/costmap', self.costmap_callback, 1
        )

        self.game_state_sub = self.create_subscription(
            GameState, '/game/state', self.game_state_callback, 10
        )

        self.game_target_viz_pub = self.create_publisher(
            PoseStamped, '/game/target_in_map', 10
        )

        self.approach_goal_reached_pub = self.create_publisher(
            Bool, '/game/approach_goal_reached', 10
        )

        self.viewed_map_pub = self.create_publisher(
            OccupancyGrid, '/viewed_map', 1
        )

        self.marker_pub = self.create_publisher(
            Marker, '/visualization_marker', 10
        )
        self.ball_marker_id = 0

        self.object_detected = False
        self.returning_to_origin_once = False
        self.exploration_complete = False

        self.current_goal = None
        self.active_goal = None
        self.goal_start_time = None
        self.failed_goals = []
        self.visited_goals = []
        self.MIN_GOAL_SEPARATION_M = 0.2

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.game_state = None
        self.game_target_pose = Pose()
        self.game_target_pose.orientation.w = 1.0

        self.approach_standoff_m = APPROACH_STANDOFF_M
        self.is_spinning = False

        self.saved_frontier_goal = None
        self.last_spin_check_time = 0.0
        self.last_spin_was_exploration = False
        self.frontier_progress_since_last_exploration_spin = True
        self.has_driven_to_frontier = False
        self.frontier_start_position = None
        self.frontier_start_time = None
        self.just_resumed_from_spin = False
        self.MIN_MOVEMENT_FOR_SPIN_M = 1.25
        self.MIN_TIME_FOR_SPIN_S = 3.0

        self.initial_pose = self.wait_for_initial_pose()
        self.get_logger().info(
            f"Initial pose: ({self.initial_pose.position.x:.2f}, "
            f"{self.initial_pose.position.y:.2f})"
        )

        if LIMIT_AREA:
            global LIMIT_CENTER_X, LIMIT_CENTER_Y
            LIMIT_CENTER_X = self.initial_pose.position.x
            LIMIT_CENTER_Y = self.initial_pose.position.y

        self.last_spin_check_time = self.get_clock().now().nanoseconds / 1e9
        self.timer = self.create_timer(0.5, self.exploration_loop)

    def wait_for_initial_pose(self) -> Pose:
        """Wait for map and TF data, then return the initial robot pose in map frame."""
        while rclpy.ok() and self.current_map is None:
            rclpy.spin_once(self, timeout_sec=1.0)

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)
            try:
                if self.tf_buffer.can_transform('map', 'base_link', rclpy.time.Time()):
                    t = self.tf_buffer.lookup_transform(
                        'map', 'base_link', rclpy.time.Time()
                    )
                    p = Pose()
                    p.position.x = t.transform.translation.x
                    p.position.y = t.transform.translation.y
                    p.orientation = t.transform.rotation
                    return p
            except Exception:
                pass
            time.sleep(0.1)

        return Pose()

    def map_callback(self, msg: OccupancyGrid):
        """Store the latest map and handle viewed_map initialization or resizing."""
        self.current_map = msg

        if self.viewed_map is None:
            h, w = msg.info.height, msg.info.width
            self.viewed_map = np.zeros((h, w), dtype=np.int8)
            self.last_map_info = msg.info
            return

        info = msg.info
        last_info = self.last_map_info

        if (
            info.width != last_info.width
            or info.height != last_info.height
            or info.origin.position.x != last_info.origin.position.x
            or info.origin.position.y != last_info.origin.position.y
        ):
            self.resize_viewed_map(msg)

        self.last_map_info = info

    def costmap_callback(self, msg: OccupancyGrid):
        """Store the latest global costmap for safety checks."""
        self.global_costmap = msg

    def is_goal_safe(self, wx, wy):
        """Return True if the world coordinate is safe according to the costmap."""
        if self.global_costmap is None:
            return True

        info = self.global_costmap.info
        mx = int((wx - info.origin.position.x) / info.resolution)
        my = int((wy - info.origin.position.y) / info.resolution)

        if not (0 <= mx < info.width and 0 <= my < info.height):
            return False

        cost = self.global_costmap.data[my * info.width + mx]
        return not (cost > 50 or cost == -1)

    def game_state_callback(self, msg: GameState):
        """Update game state and transform detected target pose into map frame."""
        self.game_state = msg.state

        detection_time = None
        if hasattr(msg, 'header') and msg.header.stamp:
            detection_time = rclpy.time.Time.from_msg(msg.header.stamp)

        transformed = self.transform_pose_to_map(msg.pose, detection_time)

        if transformed:
            self.game_target_pose = transformed
            viz_msg = PoseStamped()
            viz_msg.header.frame_id = 'map'
            viz_msg.header.stamp = self.get_clock().now().to_msg()
            viz_msg.pose = transformed
            self.game_target_viz_pub.publish(viz_msg)
        else:
            self.game_target_pose = Pose()
            self.game_target_pose.orientation.w = 1.0

    def resize_viewed_map(self, new_map_msg):
        """Resize viewed_map to match a resized SLAM map, preserving old data."""
        new_info = new_map_msg.info
        old_info = self.last_map_info

        new_h, new_w = new_info.height, new_info.width
        new_viewed = np.zeros((new_h, new_w), dtype=np.int8)

        res = new_info.resolution
        dx = int(round((old_info.origin.position.x - new_info.origin.position.x) / res))
        dy = int(round((old_info.origin.position.y - new_info.origin.position.y) / res))

        old_h, old_w = self.viewed_map.shape

        src_y_start, src_y_end = 0, old_h
        src_x_start, src_x_end = 0, old_w
        dst_y_start, dst_y_end = dy, dy + old_h
        dst_x_start, dst_x_end = dx, dx + old_w

        if dst_y_start < 0:
            src_y_start -= dst_y_start
            dst_y_start = 0
        if dst_x_start < 0:
            src_x_start -= dst_x_start
            dst_x_start = 0
        if dst_y_end > new_h:
            diff = dst_y_end - new_h
            dst_y_end = new_h
            src_y_end -= diff
        if dst_x_end > new_w:
            diff = dst_x_end - new_w
            dst_x_end = new_w
            src_x_end -= diff

        if src_y_start < src_y_end and src_x_start < src_x_end:
            new_viewed[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = \
                self.viewed_map[src_y_start:src_y_end, src_x_start:src_x_end]

        self.viewed_map = new_viewed

    def map_to_world(self, mx, my):
        """Convert map indices to world coordinates."""
        info = self.current_map.info
        wx = info.origin.position.x + (mx + 0.5) * info.resolution
        wy = info.origin.position.y + (my + 0.5) * info.resolution
        return wx, wy

    def world_to_map(self, wx, wy):
        """Convert world coordinates to map indices."""
        info = self.current_map.info
        mx = int((wx - info.origin.position.x) / info.resolution)
        my = int((wy - info.origin.position.y) / info.resolution)
        return mx, my

    def get_map_array(self):
        """Return the occupancy grid as a 2D NumPy array."""
        info = self.current_map.info
        return np.array(self.current_map.data, dtype=np.int8).reshape(
            info.height, info.width
        )

    def quaternion_to_yaw(self, orientation) -> float:
        """Extract yaw angle from a quaternion."""
        r = R.from_quat([
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w
        ])
        _, _, yaw = r.as_euler('xyz')
        return yaw

    def get_robot_pose(self) -> Pose:
        """Return the current robot pose in map frame."""
        try:
            t = self.tf_buffer.lookup_transform(
                'map', 'base_link', rclpy.time.Time()
            )
            p = Pose()
            p.position.x = t.transform.translation.x
            p.position.y = t.transform.translation.y
            p.orientation = t.transform.rotation
            return p
        except Exception:
            p = Pose()
            p.orientation.w = 1.0
            return p

    def is_frontier(self, data, x, y, w, h):
        """Return True if the cell is a valid frontier."""
        if data[y, x] != FREE:
            return False

        if not any(
            0 <= x + dx < w and 0 <= y + dy < h and data[y + dy, x + dx] == UNKNOWN
            for dx in [-1, 0, 1]
            for dy in [-1, 0, 1]
            if not (dx == 0 and dy == 0)
        ):
            return False

        for dx in range(-BUFFER_CELLS, BUFFER_CELLS + 1):
            for dy in range(-BUFFER_CELLS, BUFFER_CELLS + 1):
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h:
                    if data[ny, nx] == OCCUPIED:
                        return False

        return True

    def bfs_cluster(self, start, data, visited):
        """Collect a connected cluster of frontier cells using BFS."""
        queue = deque([start])
        cluster = []
        visited[start[1], start[0]] = True
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        while queue:
            x, y = queue.popleft()
            cluster.append((x, y))
            for dx, dy in dirs:
                nx, ny = x + dx, y + dy
                if (
                    0 <= nx < data.shape[1]
                    and 0 <= ny < data.shape[0]
                    and not visited[ny, nx]
                    and self.is_frontier(data, nx, ny, data.shape[1], data.shape[0])
                ):
                    visited[ny, nx] = True
                    queue.append((nx, ny))

        return cluster

    def transform_pose_to_map(self, pose_cam, detection_time=None):
        """Transform a pose from camera frame to map frame."""
        try:
            if detection_time is None:
                detection_time = rclpy.time.Time()

            t = self.tf_buffer.lookup_transform(
                'map',
                'oakd_rgb_camera_optical_frame',
                detection_time
            )
            return do_transform_pose(pose_cam, t)
        except Exception:
            return None

    def filter_clusters(self, clusters, data):
        """Filter frontier clusters by size and distance from map borders."""
        h, w = data.shape
        filtered = []

        for c in clusters:
            if len(c) < MIN_CLUSTER_CELLS:
                continue

            cx = sum(p[0] for p in c) / len(c)
            cy = sum(p[1] for p in c) / len(c)

            if (
                cx < BORDER_MARGIN_CELLS
                or cy < BORDER_MARGIN_CELLS
                or cx >= w - BORDER_MARGIN_CELLS
                or cy >= h - BORDER_MARGIN_CELLS
            ):
                continue

            filtered.append((cx, cy, len(c)))

        return filtered

    def within_limit_area(self, wx, wy):
        """Return True if the point lies within the exploration bounds."""
        if not LIMIT_AREA:
            return True

        half = LIMIT_SIZE_M / 2.0
        return (
            LIMIT_CENTER_X - half <= wx <= LIMIT_CENTER_X + half
            and LIMIT_CENTER_Y - half <= wy <= LIMIT_CENTER_Y + half
        )

    def is_near_failed_goal(self, wx, wy):
        """Check if a point is too close to a failed or visited goal."""
        near_failed = any(
            np.hypot(wx - gx, wy - gy) < self.MIN_GOAL_SEPARATION_M
            for gx, gy in self.failed_goals
        )
        near_visited = any(
            np.hypot(wx - gx, wy - gy) < self.MIN_GOAL_SEPARATION_M
            for gx, gy in self.visited_goals
        )
        return near_failed or near_visited

    def is_exploration_state(self):
        """Return True if the game is in exploration state."""
        return self.game_state == GAME_STATE_EXPLORING

    def is_approach_state(self):
        """Return True if the game is in approach state."""
        return self.game_state == GAME_STATE_APPROACHING

    def is_verifying_state(self):
        """Return True if the game is in verification state."""
        return self.game_state == GAME_STATE_VERIFYING

    def is_reporting_state(self):
        """Return True if the game is in reporting state."""
        return self.game_state == GAME_STATE_REPORTING

    def build_approach_goal(self):
        """Create a navigation goal that stops short of the target."""
        robot_pose = self.get_robot_pose()
        target = self.game_target_pose

        dx = target.position.x - robot_pose.position.x
        dy = target.position.y - robot_pose.position.y
        dist = np.hypot(dx, dy)

        if dist < 1e-6:
            return None

        travel = max(dist - self.approach_standoff_m, 0.0)
        scale = travel / dist if dist > 0 else 0.0

        goal_x = robot_pose.position.x + dx * scale
        goal_y = robot_pose.position.y + dy * scale

        yaw = atan2(dy, dx)
        qz = sin(yaw / 2.0)
        qw = cos(yaw / 2.0)

        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = goal_x
        goal.pose.position.y = goal_y
        goal.pose.orientation.z = qz
        goal.pose.orientation.w = qw

        return goal

    def goals_are_close(self, g1: PoseStamped, g2: PoseStamped, tol: float = 0.05):
        """Return True if two goals are closer than the given tolerance."""
        if g1 is None or g2 is None:
            return False

        dx = g1.pose.position.x - g2.pose.position.x
        dy = g1.pose.position.y - g2.pose.position.y
        return np.hypot(dx, dy) < tol

    def cancel_active_goal(self, reason: str):
        """Cancel the current Nav2 task and reset goal tracking."""
        self.get_logger().info(reason)
        try:
            self.navigator.cancelTask()
        except Exception:
            pass

        if self.current_goal == "frontier":
            self.frontier_start_position = None
            self.frontier_start_time = None
            self.just_resumed_from_spin = False

        self.active_goal = None
        self.current_goal = None
        self.goal_start_time = None

    def find_random_known_goal(self):
        """Pick a random goal in known free space as a fallback."""
        if self.current_map is None or self.viewed_map is None:
            return None

        grid = self.get_map_array()
        valid_indices = np.argwhere(
            (grid == FREE) & (self.viewed_map == OBSERVED)
        )

        if valid_indices.size == 0:
            return None

        pose = self.get_robot_pose()
        rx, ry = pose.position.x, pose.position.y

        for _ in range(20):
            my, mx = valid_indices[random.randint(0, len(valid_indices) - 1)]
            wx, wy = self.map_to_world(mx, my)

            if not self.within_limit_area(wx, wy):
                continue
            if self.is_near_failed_goal(wx, wy):
                continue
            if not self.is_goal_safe(wx, wy):
                continue

            if np.hypot(wx - rx, wy - ry) < 1.0:
                continue

            goal = PoseStamped()
            goal.header.frame_id = 'map'
            goal.header.stamp = self.get_clock().now().to_msg()
            goal.pose.position.x = wx
            goal.pose.position.y = wy
            goal.pose.orientation.w = 1.0
            return goal

        return None

    def find_frontier(self):
        """Find the best frontier goal based on the selected strategy."""
        if self.current_map is None:
            return None

        info = self.current_map.info
        grid = self.get_map_array()
        visited = np.zeros_like(grid, dtype=bool)

        pose = self.get_robot_pose()
        rx, ry = pose.position.x, pose.position.y

        clusters = []
        for y in range(info.height):
            for x in range(info.width):
                if not visited[y, x] and self.is_frontier(
                    grid, x, y, info.width, info.height
                ):
                    clusters.append(self.bfs_cluster((x, y), grid, visited))

        cluster_centroids = self.filter_clusters(clusters, grid)

        if not cluster_centroids:
            return self.find_random_known_goal()

        best_pt = None
        best_score = None

        for cx, cy, size in cluster_centroids:
            wx, wy = self.map_to_world(int(cx), int(cy))

            if not self.within_limit_area(wx, wy):
                continue
            if self.is_near_failed_goal(wx, wy):
                continue
            if not self.is_goal_safe(wx, wy):
                continue

            dist = np.hypot(wx - rx, wy - ry)

            if EXPLORATION_STRATEGY == "closest":
                score = -dist
            elif EXPLORATION_STRATEGY == "farthest":
                score = dist
            else:
                score = size / (dist + 1e-6)

            if best_score is None or score > best_score:
                best_score = score
                best_pt = (wx, wy)

        if not best_pt:
            return self.find_random_known_goal()

        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = best_pt[0]
        goal.pose.position.y = best_pt[1]
        goal.pose.orientation.w = 1.0
        return goal

    def update_viewed_map(self):
        """Update viewed_map using ray casting within the camera field of view."""
        if self.current_map is None or self.viewed_map is None:
            return

        pose = self.get_robot_pose()
        rx, ry = pose.position.x, pose.position.y
        yaw = self.quaternion_to_yaw(pose.orientation)

        grid = self.get_map_array()
        h, w = self.viewed_map.shape
        if grid.shape != (h, w):
            return

        resolution = self.current_map.info.resolution
        fov_rad = np.deg2rad(FOV_ANGLE_DEG)
        start_angle = yaw - fov_rad / 2
        end_angle = yaw + fov_rad / 2
        step_rad = np.deg2rad(RAY_STEP_DEG)

        angle = start_angle
        while angle <= end_angle:
            self.cast_single_ray(rx, ry, angle, grid, w, h, resolution)
            angle += step_rad

    def cast_single_ray(self, rx, ry, angle, grid, w, h, res):
        """Cast a single ray and mark observed cells until blocked."""
        dx = math.cos(angle)
        dy = math.sin(angle)

        step_dist = res * 0.5
        max_steps = int(FOV_RANGE_M / step_dist)
        current_dist = 0.0

        for _ in range(max_steps):
            current_dist += step_dist
            wx = rx + dx * current_dist
            wy = ry + dy * current_dist

            mx, my = self.world_to_map(wx, wy)
            if not (0 <= mx < w and 0 <= my < h):
                break

            cell_value = grid[my, mx]
            self.viewed_map[my, mx] = OBSERVED

            if cell_value in (OCCUPIED, UNKNOWN):
                break

    def publish_viewed_map(self):
        """Publish the viewed_map as an OccupancyGrid for visualization."""
        if self.current_map is None or self.viewed_map is None:
            return

        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.info = self.current_map.info

        if (
            msg.info.height != self.viewed_map.shape[0]
            or msg.info.width != self.viewed_map.shape[1]
        ):
            return

        viz_map = np.zeros_like(self.viewed_map, dtype=np.int8)
        viz_map[self.viewed_map == OBSERVED] = 100
        msg.data = viz_map.flatten().tolist()
        self.viewed_map_pub.publish(msg)

    def is_spin_necessary(self) -> bool:
        """Return True if a spin would reveal significant unseen free space nearby."""
        if self.current_map is None or self.viewed_map is None:
            return False

        pose = self.get_robot_pose()
        rx, ry = pose.position.x, pose.position.y
        info = self.current_map.info

        grid = self.get_map_array()
        h, w = self.viewed_map.shape
        if grid.shape != (h, w):
            return False

        r_cells = int(SPIN_CHECK_RANGE_M / info.resolution)
        center_mx, center_my = self.world_to_map(rx, ry)

        total_free = 0
        unobserved_free = 0

        for dy in range(-r_cells, r_cells + 1):
            for dx in range(-r_cells, r_cells + 1):
                mx, my = center_mx + dx, center_my + dy
                if 0 <= mx < w and 0 <= my < h:
                    if grid[my, mx] == FREE:
                        wx, wy = self.map_to_world(mx, my)
                        if np.hypot(wx - rx, wy - ry) <= SPIN_CHECK_RANGE_M:
                            total_free += 1
                            if self.viewed_map[my, mx] != OBSERVED:
                                unobserved_free += 1

        if total_free == 0:
            return False

        return (unobserved_free / total_free) > VIEWED_MAP_SPIN_THRESHOLD

    def perform_nav2_spin(self, is_exploration: bool = False):
        """Trigger a Nav2 spin behavior, optionally for exploration."""
        if self.current_goal == "spinning":
            return

        if self.current_goal == "frontier" and self.active_goal:
            self.saved_frontier_goal = self.active_goal

        try:
            self.navigator.cancelTask()
        except Exception:
            pass

        if is_exploration:
            self.last_spin_was_exploration = True
            self.frontier_progress_since_last_exploration_spin = False
            self.frontier_start_position = None
            self.frontier_start_time = None

        self.current_goal = "spinning"
        self.goal_start_time = self.get_clock().now().nanoseconds / 1e9
        self.navigator.spin(spin_dist=6.28)

    def can_spin_for_exploration(self) -> bool:
        """Check if conditions allow another exploration spin."""
        if not self.has_driven_to_frontier:
            return True

        if not self.last_spin_was_exploration:
            return True

        if (
            self.current_goal == "frontier"
            and self.frontier_start_position is not None
            and self.frontier_start_time is not None
        ):
            robot_pose = self.get_robot_pose()
            now = self.get_clock().now().nanoseconds / 1e9

            distance_moved = np.hypot(
                robot_pose.position.x - self.frontier_start_position.position.x,
                robot_pose.position.y - self.frontier_start_position.position.y
            )
            time_elapsed = now - self.frontier_start_time

            if (
                distance_moved >= self.MIN_MOVEMENT_FOR_SPIN_M
                or time_elapsed >= self.MIN_TIME_FOR_SPIN_S
            ):
                self.frontier_progress_since_last_exploration_spin = True
                return True

        return self.frontier_progress_since_last_exploration_spin

    def exploration_loop(self):
        """Main periodic loop handling exploration, approach, spins, and state changes."""
        now = self.get_clock().now().nanoseconds / 1e9
        enable_navigation = self.get_parameter(
            'enable_navigation'
        ).get_parameter_value().bool_value

        if self.current_map is None:
            return

        self.update_viewed_map()
        self.publish_viewed_map()

        exploring_allowed = self.is_exploration_state()
        approaching_state = self.is_approach_state()
        verifying_state = self.is_verifying_state()
        reporting_state = self.is_reporting_state()

        if reporting_state:
            if self.active_goal or self.current_goal:
                self.cancel_active_goal("Reporting state reached.")
            return

        if approaching_state and self.current_goal == "spinning":
            self.cancel_active_goal("Approach state detected. Cancelling spin.")

        if self.current_goal == "spinning":
            if not self.navigator.isTaskComplete():
                return

            self.last_spin_check_time = now

            if self.saved_frontier_goal and enable_navigation:
                self.navigator.goToPose(self.saved_frontier_goal)
                self.active_goal = self.saved_frontier_goal
                self.current_goal = "frontier"
                self.frontier_start_position = self.get_robot_pose()
                self.frontier_start_time = now
                self.just_resumed_from_spin = True
                self.saved_frontier_goal = None
            else:
                self.current_goal = None
            return

        if verifying_state:
            if self.current_goal not in [None, "spinning"]:
                self.cancel_active_goal("Entering verification state.")
            if self.current_goal != "spinning":
                self.perform_nav2_spin(is_exploration=False)
            return

        if self.current_goal == "frontier":
            if (now - self.last_spin_check_time) >= SPIN_CHECK_INTERVAL_S:
                if self.is_spin_necessary() and self.can_spin_for_exploration():
                    self.perform_nav2_spin(is_exploration=True)
                    return
                self.last_spin_check_time = now

        if approaching_state:
            if self.current_goal not in [None, "approach"]:
                self.cancel_active_goal("Switching to approach state.")

            approach_goal = self.build_approach_goal()
            if approach_goal and enable_navigation:
                if (
                    self.current_goal != "approach"
                    or not self.goals_are_close(approach_goal, self.active_goal)
                ):
                    try:
                        self.publish_ball_marker(self.game_target_pose)
                        self.navigator.goToPose(approach_goal)
                        self.active_goal = approach_goal
                        self.current_goal = "approach"
                        self.goal_start_time = now

                        msg = Bool()
                        msg.data = False
                        self.approach_goal_reached_pub.publish(msg)
                    except Exception:
                        self.active_goal = None
                        self.current_goal = None
                        self.goal_start_time = None
            return

        if self.active_goal is not None:
            robot_pose = self.get_robot_pose()
            goal_pose = self.active_goal.pose
            dist_to_goal = np.hypot(
                goal_pose.position.x - robot_pose.position.x,
                goal_pose.position.y - robot_pose.position.y
            )

            if dist_to_goal <= GOAL_TOLERANCE_M:
                # Approach goal reached handling
                if self.current_goal == "approach":
                    msg = Bool()
                    msg.data = True
                    self.approach_goal_reached_pub.publish(msg)

                # Frontier goal reached handling, with protection after resuming from spin
                if self.current_goal == "frontier":
                    self.has_driven_to_frontier = True

                    if self.just_resumed_from_spin:
                        # Prevent infinite spin->resume->spin loops by treating immediate arrival as visited.
                        self.get_logger().info("[SPIN] Just resumed from spin and already at goal; marking visited.")
                        self.visited_goals.append(
                            (goal_pose.position.x, goal_pose.position.y)
                        )
                        self.active_goal = None
                        self.current_goal = None
                        self.goal_start_time = None
                        self.frontier_start_position = None
                        self.frontier_start_time = None
                        self.just_resumed_from_spin = False
                        return

                    # Normal frontier arrival: mark progress and record visited
                    self.frontier_progress_since_last_exploration_spin = True
                    self.last_spin_was_exploration = False
                    self.frontier_start_position = None
                    self.frontier_start_time = None
                    self.just_resumed_from_spin = False
                    self.visited_goals.append(
                        (goal_pose.position.x, goal_pose.position.y)
                    )

                self.active_goal = None
                self.current_goal = None
                self.goal_start_time = None
                return

            if (
                self.goal_start_time
                and (now - self.goal_start_time) > GOAL_TIMEOUT_S
            ):
                try:
                    self.navigator.cancelTask()
                except Exception:
                    pass

                if self.active_goal:
                    gx = self.active_goal.pose.position.x
                    gy = self.active_goal.pose.position.y
                    self.failed_goals.append((gx, gy))

                self.active_goal = None
                self.current_goal = None
                self.goal_start_time = None
            return

        if self.current_goal is None and exploring_allowed:
            goal = self.find_frontier()
            if goal and enable_navigation:
                try:
                    self.navigator.goToPose(goal)
                    self.active_goal = goal
                    self.current_goal = "frontier"
                    self.goal_start_time = now
                    self.frontier_start_position = self.get_robot_pose()
                    self.frontier_start_time = now
                    self.just_resumed_from_spin = False
                except Exception:
                    self.active_goal = None
                    self.current_goal = None
                    self.goal_start_time = None
            elif goal is None:
                self.exploration_complete = True

    def publish_ball_marker(self, pose, delete: bool = False):
        """Publish a red sphere marker at the given pose in map frame."""
        marker = Marker()
        marker.header.frame_id = 'map'
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.ns = 'ball_marker'
        marker.id = self.ball_marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.DELETE if delete else Marker.ADD

        marker.pose = pose.pose if hasattr(pose, 'pose') else pose
        marker.scale.x = 0.20
        marker.scale.y = 0.20
        marker.scale.z = 0.20
        marker.color.r = 1.0
        marker.color.g = 0.0
        marker.color.b = 0.0
        marker.color.a = 0.9

        self.marker_pub.publish(marker)

    def destroy_node(self):
        """Cancel any active navigation and cleanly shut down the node."""
        try:
            self.navigator.cancelTask()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    """Entry point for the frontier explorer node."""
    rclpy.init(args=args)
    node = FrontierExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
