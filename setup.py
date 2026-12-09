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
                # Python's own CFLAGS can carry -fwrapv or -fno-strict-overflow (wrapping signed
                # arithmetic), which costs the core's loops several percent; the core doesn't rely on it.
                # -pthread for the optional worker threads (napa_set_threads); older glibc keeps them in libpthread.
                # -ffp-contract=off: Clang, and GCC outside ISO mode, fuse a * b + c into one rounding where the CPU
                # has a multiply-add (every ARM64), so detections would differ between builds and machines.
                # -g0: Python's CFLAGS usually carry -g, which more than doubles the shipped library.
                extension.extra_compile_args = [
                    "-O3",
                    "-g0",
                    "-std=c99",
                    "-ffp-contract=off",
                    "-fvisibility=hidden",
                    "-fno-wrapv",
                    "-pthread",
                ]
                extension.extra_link_args = ["-pthread"]
                extension.libraries = ["m"]
        super().build_extensions()

    def get_libraries(self, ext: Extension) -> list[str]:
        # The core never calls Python's C API. Android's Python would link it to libpython3.X, tying the
        # py3-none wheel to one Python version.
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
            # napa_core.c #includes its parts from core/: a change to any of them rebuilds the library.
            depends=[
                f"{NATIVE}/napa_core.h",
                f"{NATIVE}/families.h",
                *sorted(glob(f"{NATIVE}/core/*.c")),
                *sorted(glob(f"{NATIVE}/families/*.h")),
            ],
            include_dirs=[NATIVE],
            # Napa is the C core: installing without a C compiler fails rather than shipping no detector.
            optional=False,
        )
    ],
    cmdclass={"build_ext": BuildNative, "bdist_wheel": PlatformWheel},
)
