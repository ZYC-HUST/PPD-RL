from setuptools import setup, find_packages

setup(
    name="colgym",
    version="1.0.0",
    description="A Gymnasium environment for ColBench-style collaborative backend programming "
                "(IRA-RL fourth gym; action space aligned with Travel/Tau/Tau2 Gyms)",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "gymnasium",
        "numpy",
        "openai",
        "pandas",
    ],
    include_package_data=True,
)
