from glob import glob
from setuptools import find_packages, setup

package_name = 'object_retrieval'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=[
        'setuptools',
        'pyttsx3',
    ],
    zip_safe=True,
    maintainer='xanderdur',
    maintainer_email='xdurieux@ugent.be',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'ux_lightring = object_retrieval.ux_lightring:main',
            'ux_speech = object_retrieval.ux_speech:main',
            'game = object_retrieval.game:main',
        ],
    },
)
