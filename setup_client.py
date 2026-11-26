from setuptools import setup, Extension
import pybind11

ext_modules = [
    Extension(
        "fl_client",
        ["client.cpp"],
        include_dirs=[pybind11.get_include()],
        language="c++",
        libraries=["ws2_32"],
        extra_compile_args=["-O3", "-std=c++17"],
        extra_link_args=["-static", "-static-libgcc", "-static-libstdc++"],
    ),
]

setup(
    name="fl_client",
    version="0.1.0",
    ext_modules=ext_modules,
)