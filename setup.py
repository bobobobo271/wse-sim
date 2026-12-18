from Cython.Build import cythonize
from setuptools import Extension, setup

scheduler = Extension(
    "wse_sim.engine._native",
    ["wse_sim/engine/_native.pyx"],
    language="c++",
    extra_compile_args=["-O3", "-std=c++17"],
)
setup(ext_modules=cythonize([scheduler], build_dir="build/cython", language_level=3))
