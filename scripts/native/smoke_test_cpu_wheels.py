"""Install matching base/native CPU wheels into a clean environment and smoke-test them."""

from __future__ import annotations

import argparse
import os
import subprocess
import tempfile
import venv
import zipfile
from pathlib import Path

from validate_release_artifacts import _check_native_wheel, read_wheel_metadata


def _one_wheel(directory: Path, pattern: str) -> Path:
    wheels = sorted(directory.glob(pattern))
    if len(wheels) != 1:
        raise RuntimeError(f"expected one {pattern} in {directory}, found {wheels}")
    return wheels[0].resolve()


def _assert_native_legal_files(wheel: Path) -> None:
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    required_suffixes = ("/licenses/LICENSE", "/licenses/NOTICE")
    for suffix in required_suffixes:
        if not any(name.endswith(suffix) for name in names):
            raise RuntimeError(f"{wheel.name} is missing {suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--native-dir", type=Path, required=True)
    parser.add_argument("--find-links", type=Path)
    args = parser.parse_args()

    base_wheel = _one_wheel(args.base_dir, "renewable_huber-*.whl")
    native_wheel = _one_wheel(args.native_dir, "renewable_huber_native_cpu-*.whl")
    _assert_native_legal_files(native_wheel)
    base_metadata = read_wheel_metadata(base_wheel)
    native_errors = _check_native_wheel(
        read_wheel_metadata(native_wheel),
        kind="cpu",
        expected_version=base_metadata.version,
    )
    if native_errors:
        raise RuntimeError("incompatible CPU wheel metadata:\n- " + "\n- ".join(native_errors))

    with tempfile.TemporaryDirectory(prefix="renewable-huber-native-cpu-") as directory:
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
        subprocess.run(
            [str(python), "-m", "pip", "check"],
            check=True,
            cwd=environment,
        )
        subprocess.run(
            [
                str(python),
                "-I",
                "-c",
                (
                    "import numpy as np; "
                    "from renewable_huber import RenewableHuberRegressor, __version__; "
                    "from renewable_huber import _native_cpu; "
                    "X=np.arange(24,dtype=np.float64).reshape(8,3); "
                    "y=np.arange(8,dtype=np.float64); "
                    "m=RenewableHuberRegressor(backend='native_cpu',"
                    "fit_intercept=False,max_iter=20).fit(X,y); "
                    f"assert __version__=={base_metadata.version!r}; "
                    "assert _native_cpu.version()['engine_version']==__version__; "
                    "assert _native_cpu.version()['abi_version']==1; "
                    "assert _native_cpu.version()['python_api_version']==2; "
                    "assert _native_cpu.version()['supports_engine_thread_pool']; "
                    "assert _native_cpu.version()['implicit_intercept']; "
                    "assert _native_cpu.version()['supports_l1_refine']; "
                    "assert m.predict(X).shape==(8,); "
                    "X=np.random.default_rng(7).normal(size=(96,3)); "
                    "y=X[:,0]-0.5*X[:,1]+1.0; "
                    "params=dict(penalty='l1',l1_refine=True,tol=1e-9,max_iter=500); "
                    "native=RenewableHuberRegressor(backend='native_cpu',n_jobs=2,"
                    "**params).fit(X,y); "
                    "oracle=RenewableHuberRegressor(backend='numpy',**params).fit(X,y); "
                    "assert native.diagnostics_.converged and native.n_jobs_==2; "
                    "np.testing.assert_allclose(native.predict(X),oracle.predict(X),atol=1e-7)"
                ),
            ],
            check=True,
            cwd=environment,
        )
    print(f"Clean wheel smoke passed: {base_wheel.name} + {native_wheel.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
