from setuptools import find_packages, setup

package_name = "frontier_exploration"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="robbe",
    maintainer_email="robbe@example.com",
    description="Frontier-based exploration node using Nav2 Simple Commander.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "frontier_explorer = frontier_exploration.exploration_node:main",
        ],
    },
)
