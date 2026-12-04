# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import os

from setuptools import find_namespace_packages, setup

# Modified for the LiAMSAM inference distribution.
NAME = "liam_sam"
VERSION = "1.0.0"
DESCRIPTION = "LiAM-SAM lifecycle-aware multi-object tracking"
URL = "https://arxiv.org/abs/2609.28078"
AUTHOR = "Grégoire Francisco, Alessandro D'Amico, Samuele Costantini, Gianpiero Francesca, Lorenzo Garattoni"
LICENSE = "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International"

with open("README.md", encoding="utf-8") as f:
    LONG_DESCRIPTION = f.read()

REQUIRED_PACKAGES = [
    "torch>=2.8,<2.9",
    "torchvision>=0.23,<0.24",
    "numpy>=1.26,<3",
    "tqdm>=4.66",
    "hydra-core==1.3.2",
    "iopath>=0.1.10",
    "pillow>=10",
    "scipy>=1.11",
    "kornia>=0.8,<0.9",
    "psutil>=5.9",
    "eva-decord>=0.6.1",
    "matplotlib>=3.9",
    "opencv-python>=4.10,<5",
    "rfdetr==1.2.1",
    "supervision==0.25.1",
    "roboflow==1.1.63",
    "transformers==4.51.0",
    "peft==0.15.2",
]
EXTRA_PACKAGES = {
    "benchmark": ["trackeval==1.1.0"],
    "dev": ["pytest>=8", "build>=1", "wheel>=0.45"],
}

# By default, we also build the SAM 2 CUDA extension.
# You may turn off CUDA build with `export SAM2_BUILD_CUDA=0`.
BUILD_CUDA = os.getenv("SAM2_BUILD_CUDA", "1") == "1"
# By default, we allow SAM 2 installation to proceed even with build errors.
# You may force stopping on errors with `export SAM2_BUILD_ALLOW_ERRORS=0`.
BUILD_ALLOW_ERRORS = os.getenv("SAM2_BUILD_ALLOW_ERRORS", "1") == "1"

# Catch and skip errors during extension building and print a warning message
# (note that this message only shows up under verbose build mode
# "pip install -v -e ." or "python setup.py build_ext -v")
CUDA_ERROR_MSG = (
    "{}\n\n"
    "The connected-components CUDA extension could not be built. "
    "Mask post-processing that requires it will be unavailable. "
    "Use SAM2_BUILD_ALLOW_ERRORS=0 to require it for a reference run.\n"
)



def get_extensions():
    if not BUILD_CUDA:
        return []

    try:
        from torch.utils.cpp_extension import CUDAExtension

        srcs = ["liam_sam/csrc/connected_components.cu"]
        compile_args = {
            "cxx": [],
            "nvcc": [
                "-DCUDA_HAS_FP16=1",
                "-D__CUDA_NO_HALF_OPERATORS__",
                "-D__CUDA_NO_HALF_CONVERSIONS__",
                "-D__CUDA_NO_HALF2_OPERATORS__",
            ],
        }
        ext_modules = [CUDAExtension("liam_sam._C", srcs, extra_compile_args=compile_args)]
    except Exception as e:
        if BUILD_ALLOW_ERRORS:
            print(CUDA_ERROR_MSG.format(e))
            ext_modules = []
        else:
            raise e

    return ext_modules


cmdclass = {}
if BUILD_CUDA:
    try:
        from torch.utils.cpp_extension import BuildExtension

        class BuildExtensionIgnoreErrors(BuildExtension):

            def finalize_options(self):
                try:
                    super().finalize_options()
                except Exception as e:
                    print(CUDA_ERROR_MSG.format(e))
                    self.extensions = []

            def build_extensions(self):
                try:
                    super().build_extensions()
                except Exception as e:
                    print(CUDA_ERROR_MSG.format(e))
                    self.extensions = []

            def get_ext_filename(self, ext_name):
                try:
                    return super().get_ext_filename(ext_name)
                except Exception as e:
                    print(CUDA_ERROR_MSG.format(e))
                    self.extensions = []
                    return "_C.so"

        cmdclass = {
            "build_ext": (
                BuildExtensionIgnoreErrors.with_options(no_python_abi_suffix=True)
                if BUILD_ALLOW_ERRORS
                else BuildExtension.with_options(no_python_abi_suffix=True)
            )
        }
    except Exception as e:
        cmdclass = {}
        if BUILD_ALLOW_ERRORS:
            print(CUDA_ERROR_MSG.format(e))
        else:
            raise e


# Setup configuration
setup(
    name=NAME,
    version=VERSION,
    description=DESCRIPTION,
    long_description=LONG_DESCRIPTION,
    long_description_content_type="text/markdown",
    url=URL,
    author=AUTHOR,
    license=LICENSE,
    packages=find_namespace_packages(include=["liam_sam", "liam_sam.*"]),
    package_data={"liam_sam": ["configs/**/*.yaml"]},
    license_files=["LICENSE", "LICENSE_sam2", "LICENSE_cctorch", "NOTICE"],
    include_package_data=True,
    install_requires=REQUIRED_PACKAGES,
    extras_require=EXTRA_PACKAGES,
    python_requires=">=3.11",
    ext_modules=get_extensions(),
    cmdclass=cmdclass,
)
