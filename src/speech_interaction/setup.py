from setuptools import find_packages, setup

package_name = 'speech_interaction'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=[
        'setuptools',
        'sounddevice',
        'numpy',
        'openai-whisper',
    ],
    zip_safe=True,
    maintainer='robbe',
    maintainer_email='robbe@example.com',
    description='Speech interaction package for hide-and-seek game',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'audio_capture = speech_interaction.audio_capture:main',
            'speech_recognizer = speech_interaction.speech_recognizer:main',
            'hide_and_seek_logic = speech_interaction.hide_and_seek_logic:main',
        ],
    },
)

