from setuptools import setup, Extension
import pybind11
import numpy as np

ext_modules = [
    Extension(
        'calculator',
        ['bindings.cpp', 'calculator.cpp'],
        include_dirs=[pybind11.get_include()],
        language='c++',
        extra_compile_args=['-O3', '-std=c++11'],
        extra_link_args=['-static', '-static-libgcc', '-static-libstdc++'],
    ),
]

setup(
    name="calculator",
    ext_modules=ext_modules,
    install_requires=['pybind11>=2.10.0', 'numpy>=1.20.0'],
    python_requires=">=3.6",
) 