from setuptools import setup, find_packages

setup(
    name="spinor-autodj",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "librosa",
        "pydub",
        "numpy",
        "scipy",
    ],
)
