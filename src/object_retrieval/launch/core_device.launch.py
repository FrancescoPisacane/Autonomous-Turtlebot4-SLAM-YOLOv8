from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """Launch speech + game nodes for the primary device."""
    return LaunchDescription(
        [
            Node(
                package="speech_interaction",
                executable="speech_recognizer",
                name="speech_recognizer",
                output="screen",
            ),
            Node(
                package="speech_interaction",
                executable="hide_and_seek_logic",
                name="hide_and_seek_logic",
                output="screen",
            ),
            Node(
                package="speech_interaction",
                executable="audio_capture",
                name="audio_capture",
                output="screen",
            ),
            Node(
                package="object_retrieval",
                executable="ux_lightring",
                name="ux_lightring",
                output="screen",
            ),
            Node(
                package="object_retrieval",
                executable="game",
                name="game",
                output="screen",
            ),
        ]
    )

