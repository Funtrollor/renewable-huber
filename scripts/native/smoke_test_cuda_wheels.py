"""Install matching base/native CUDA wheels into a clean environment and smoke-test them."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
import venv
import zipfile
from pathlib import Path

if __package__:
    from .validate_release_artifacts import _check_native_wheel, read_wheel_metadata
else:
    from validate_release_artifacts import _check_native_wheel, read_wheel_metadata


def _one_wheel(directory: Path, pattern: str) -> Path:
    wheels = sorted(directory.glob(pattern))
    if len(wheels) != 1:
        raise RuntimeError(f"expected one {pattern} in {directory}, found {wheels}")
    return wheels[0].resolve()


def _assert_native_legal_files(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    for suffix in ("/licenses/LICENSE", "/licenses/NOTICE"):
        if not any(name.endswith(suffix) for name in names):
            raise RuntimeError(f"{wheel.name} is missing {suffix}")


def _smoke_program(version: str, *, import_only: bool) -> str:
    # Verify the wheel-supplied runtime even on build hosts where a full
    # system toolkit could otherwise hide an absent or renamed library.
    common = (
        "import os, sys; "
        "from pathlib import Path; "
        "import numpy as np; "
        "from renewable_huber import RenewableHuberRegressor, __version__; "
        "from renewable_huber import _cuda_runtime as runtime; "
        "libs, folder = ((runtime.WINDOWS_LIBRARIES, 'bin') if os.name == 'nt' "
        "else (runtime.LINUX_LIBRARIES, 'lib')); "
        "paths = runtime.pip_libraries(runtime.nvidia_roots(), libs, folder); "
        "assert paths and all(p.is_relative_to(Path(sys.prefix)) for p in paths), "
        "'incomplete pip CUDA runtime under the smoke environment'; "
        "from renewable_huber import _native_cuda; "
        f"assert __version__=={version!r}; "
        "assert _native_cuda.version()['engine_version']==__version__; "
        "assert _native_cuda.version()['abi_version']==2; "
        "assert _native_cuda.version()['python_api_version']==4; "
        "assert _native_cuda.version()['supports_cuda_graphs']; "
        "assert _native_cuda.version()['supports_fast_math']; "
        "assert _native_cuda.version()['supports_l1_refine']; "
        "assert set(_native_cuda.version()['supported_penalties'])=={'none','l1'}; "
        "assert _native_cuda.version()['device_predict']=='dlpack'; "
    )
    if import_only:
        return common + "assert isinstance(_native_cuda.is_available(), bool)"
    return (
        common + "assert _native_cuda.is_available(); "
        "X=np.arange(24,dtype=np.float32).reshape(8,3); "
        "y=np.arange(8,dtype=np.float32); "
        "m=RenewableHuberRegressor(backend='native_cuda',device='cuda',"
        "dtype='float32',fit_intercept=False,max_iter=20).fit(X,y); "
        "assert m.predict(X).shape==(8,); "
        "l1=RenewableHuberRegressor(backend='native_cuda',device='cuda',"
        "dtype='float32',penalty='l1',max_iter=20).fit(X,y); "
        "assert l1.predict(X).shape==(8,); "
        "X=np.random.default_rng(7).normal(size=(96,3)); "
        "y=X[:,0]-0.5*X[:,1]+1.0; "
        "params=dict(penalty='l1',l1_refine=True,tol=1e-9,max_iter=500); "
        "native=RenewableHuberRegressor(backend='native_cuda',**params).fit(X,y); "
        "oracle=RenewableHuberRegressor(backend='numpy',**params).fit(X,y); "
        "assert native.diagnostics_.converged; "
        "np.testing.assert_allclose(native.predict(X),oracle.predict(X),atol=1e-7)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--find-links", type=Path)
    parser.add_argument(
        "--import-only",
        action="store_true",
        help="validate wheel loading and the ABI without requiring a CUDA device",
    )
    args = parser.parse_args()

    base_wheel = _one_wheel(args.base_dir, "renewable_huber-*.whl")
    native_wheel = _one_wheel(args.native_dir, "renewable_huber_native_cuda-*.whl")
    _assert_native_legal_files(native_wheel)
    base_metadata = read_wheel_metadata(base_wheel)
    native_errors = _check_native_wheel(
        read_wheel_metadata(native_wheel),
        kind="cuda",
        expected_version=base_metadata.version,
    )
    if native_errors:
        raise RuntimeError("incompatible CUDA wheel metadata:\n- " + "\n- ".join(native_errors))

    with tempfile.TemporaryDirectory(prefix="renewable-huber-native-cuda-") as directory:
        environment = Path(directory)
        venv.EnvBuilder(with_pip=True, clear=True).create(environment)
        python = (
            environment / "Scripts" / "python.exe"
            if os.name == "nt"
            else environment / "bin" / "python"
        )
        install = [
            str(python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
        ]
        if args.find_links is not None:
            install.extend(["--no-index", "--find-links", str(args.find_links.resolve())])
        install.extend([str(base_wheel), str(native_wheel)])
        subprocess.run(install, check=True, cwd=environment)
        subprocess.run([str(python), "-m", "pip", "check"], check=True, cwd=environment)
        subprocess.run(
            [
                str(python),
                "-I",
                "-c",
                _smoke_program(base_metadata.version, import_only=args.import_only),
            ],
            check=True,
            cwd=environment,
        )
    print(f"Clean wheel smoke passed: {base_wheel.name} + {native_wheel.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
