from setuptools import setup, find_packages

setup(
    name="tau2gym",
    version="1.0.0",
    description="A Gymnasium environment wrapping tau2-bench for tool-agent-user interactions",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "gymnasium",
        "numpy",
        "pyyaml",
    ],
    include_package_data=True,
)
