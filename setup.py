"""Build Napa's native C core; all other metadata lives in pyproject.toml."""

from glob import glob

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext

NATIVE = "src/napa_vision/_native"


class BuildNative(build_ext):
    """Compile the C core as a plain shared library loaded with ctypes."""

    def build_extensions(self) -> None:
        for extension in self.extensions:
            if self.compiler.compiler_type == "msvc":
                extension.extra_compile_args = ["/O2"]
            else:
                # Disable FP contraction and override Python's overflow and debug flags.
                extension.extra_compile_args = [
                    "-O3",
                    "-g0",
                    "-std=c99",
                    "-ffp-contract=off",
                    "-fvisibility=hidden",
                    "-fstrict-overflow",
                    "-fno-wrapv",
                    "-pthread",
                ]
                extension.extra_link_args = ["-pthread"]
                extension.libraries = ["m"]
        super().build_extensions()

    def get_libraries(self, ext: Extension) -> list[str]:
        # Avoid linking libpython3.X (e.g. Android) so py3-none wheels stay version-independent.
        return list(ext.libraries)


class PlatformWheel(bdist_wheel):
    """Tag wheels py3-none-<platform>: ctypes loads the library, so one wheel serves every Python 3."""

    def get_tag(self) -> tuple[str, str, str]:
        return "py3", "none", super().get_tag()[2]


setup(
    ext_modules=[
        Extension(
            "napa_vision._native._napa_core",
            sources=[f"{NATIVE}/napa_core.c"],
            depends=[
                f"{NATIVE}/napa_core.h",
                f"{NATIVE}/families.h",
                *sorted(glob(f"{NATIVE}/core/*.c")),
                *sorted(glob(f"{NATIVE}/families/*.h")),
            ],
            include_dirs=[NATIVE],
            define_macros=[("NAPA_PYTHON_EXTENSION", "1")],
            optional=False,
        )
    ],
    cmdclass={"build_ext": BuildNative, "bdist_wheel": PlatformWheel},
)
