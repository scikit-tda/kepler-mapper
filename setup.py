#!/usr/bin/env python

from setuptools import setup

import re

VERSIONFILE = "kmapper/_version.py"
verstrline = open(VERSIONFILE, "rt").read()
VSRE = r"^__version__ = ['\"]([^'\"]*)['\"]"
mo = re.search(VSRE, verstrline, re.M)
if mo:
    verstr = mo.group(1)
else:
    raise RuntimeError("Unable to find version string in %s." % (VERSIONFILE,))

with open("README.md") as f:
    long_description = f.read()

setup(
    name="kmapper",
    version=verstr,
    description="Python implementation of Mapper algorithm for Topological Data Analysis.",
    long_description=long_description,
    long_description_content_type="text/markdown",
    author="HJ van Veen, Nathaniel Saul, David Eargle, Sam Mangham",
    author_email="info@mlwave.com, nat@saulgill.com",
    url="http://kepler-mapper.scikit-tda.org",
    license="MIT",
    packages=["kmapper"],
    include_package_data=True,
    extras_require={
        "testing": [  # `pip install -e ".[testing]"``
            "anywidget",
            "pytest",  # ~=6.2.5",
            "networkx",  # ~=2.5.1",
            "matplotlib",  # ~=3.3.4",
            "igraph",
            "plotly",  # ~=5.3.1",
            "ipywidgets",  # ~=7.6.5",
        ],
            # required for building some jupyter notebooks.
            # uncomment if rebuilding the notebooks.
            ## Plotly-Demo.ipynb
            # "cmocean~=2.0",
            # "kaleido~=0.2.1",
            ## Confidence-Graphs.ipynb
            # "tensorflow~=2.2.0",
            # "pillow",
            # "xgboost",
            # "scikit-image"
    },
