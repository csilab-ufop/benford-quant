from setuptools import setup, find_packages

setup(
    name="benford-quant",
    version="0.1.0",
    author="",
    author_email="",
    description="",
    long_description=open('README.md').read(),
    long_description_content_type="text/markdown",
    url="",
    packages=find_packages(),
    classifiers=[],
    python_requires='>=3.9',
    install_requires=[
        "torch",
        "numpy",
        "transformers",
        "datasets",
        "accelerate",
        "pyyaml",
        "scipy",
        "matplotlib",
        "seaborn",
    ],
)
