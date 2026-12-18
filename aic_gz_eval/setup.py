from glob import glob

from setuptools import setup

package_name = "aic_gz_eval"

setup(
    name=package_name,
    version="0.0.1",
    packages=[],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("lib/" + package_name, glob("scripts/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Santiago Pais",
    maintainer_email="santiago.pais@focus.uy",
    description="Headless Gazebo evaluation of learned insertion policies",
    license="Apache-2.0",
)
