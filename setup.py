"""Setuptools shim for PRGminer (configured primarily via pyproject.toml)."""

from pathlib import Path
import setuptools

this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text(encoding="utf-8")

setuptools.setup(
    name="PRGminer",
    version="0.2.0",
    description="Deep learning-based two-phase prediction and classification of plant resistance genes (R-genes)",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="Naveen Duhan",
    author_email="naveen.duhan@usu.edu",
    url="https://kaabil.net/prgminer",
    license="GPL-3.0-or-later",
    python_requires=">=3.10",
    packages=setuptools.find_packages(include=["PRGminer*"]),
    include_package_data=True,
    package_data={
        "PRGminer": [
            "models/*.tflite",
            "models/*.json",
            "example/*.fasta",
        ]
    },
    install_requires=[
        "ai-edge-litert>=1.0.1; platform_system == 'Linux' or (platform_system == 'Darwin' and platform_machine == 'arm64')",
        "biopython>=1.81",
        "numpy>=1.24.0",
        "pandas>=2.1.0",
    ],
    entry_points={
        "console_scripts": [
            "PRGminer=PRGminer.__main__:main",
            "prgminer=PRGminer.__main__:main",
        ],
    },
)
