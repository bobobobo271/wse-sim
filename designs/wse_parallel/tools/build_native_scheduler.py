"""Build the optional C++ scheduler using this interpreter, Cython 3 and setuptools."""
import os
from pathlib import Path
from setuptools import Extension, setup
from Cython.Build import cythonize

if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parents[1])
    module = Extension('comparison._native', ['comparison/_native.pyx'],
                       language='c++', extra_compile_args=['-O3','-std=c++17'])
    setup(name='wse-native-scheduler', packages=['comparison'],
          ext_modules=cythonize([module], build_dir='build/cython'),
          script_args=['build_ext','--inplace'])
