from setuptools import find_packages, setup

package_name = "focus_policy"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Santiago Pais",
    maintainer_email="santiago.pais@focus.uy",
    description="focus-uy learned insertion policies as an aic_model Policy",
    license="Apache-2.0",
    tests_require=["pytest"],
)
