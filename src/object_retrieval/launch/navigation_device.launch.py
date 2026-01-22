from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    """
    Launch Nav2 (with SLAM) and the frontier explorer on the navigation device.
    """
    nav2_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("nav2_bringup"), "launch", "bringup_launch.py"]
            )
        ),
        launch_arguments={
            "use_sim_time": "false",
            "slam": "True",
            "params_file": PathJoinSubstitution(
                [FindPackageShare("nav2_bringup"), "params", "nav2_params.yaml"]
            ),
        }.items(),
    )

    rviz_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("turtlebot4_viz"), "launch", "view_robot.launch.py"]
            )
        )
    )

    frontier_node = Node(
        package="frontier_exploration",
        executable="frontier_explorer",
        name="frontier_explorer",
        output="screen",
    )

    return LaunchDescription([nav2_launch, rviz_launch, frontier_node])

