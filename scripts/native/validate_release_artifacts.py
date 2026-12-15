"""Validate base/native source metadata and a complete release wheel set."""

from __future__ import annotations

import argparse
import email
import re
import runpy
import sys
import tarfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised by the Python 3.10 CI matrix
    from pip._vendor import tomli as tomllib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_NAME = "renewable-huber"
SUPPORTED_PYTHON = ">=3.10,<3.14"
RELEASE_PYTHONS = ("cp310", "cp311", "cp312", "cp313")
RELEASE_TARGETS = {
    "cpu": {
        "windows-x86_64": r"win_amd64",
        "linux-x86_64": r"(?:manylinux_2_17_x86_64\.)?manylinux2014_x86_64",
        "linux-aarch64": r"(?:manylinux_2_17_aarch64\.)?manylinux2014_aarch64",
        "macos-x86_64": r"macosx_\d+_\d+_x86_64",
        "macos-arm64": r"macosx_\d+_\d+_arm64",
    },
    "cuda": {
        "windows-x86_64": r"win_amd64",
        "linux-x86_64": r"manylinux_2_28_x86_64",
    },
}
NATIVE_PROJECTS = {
    "cpu": ("renewable-huber-native-cpu", "_renewable_huber_native_cpu"),
    "cuda": ("renewable-huber-native-cuda", "_renewable_huber_native_cuda"),
}
# Runtime libraries each native wheel loads, supplied by NVIDIA's own wheels
# rather than bundled or taken from a system toolkit. The CUDA 12.9 floors are
# the components the release is compiled against; renewable_huber._cuda_runtime
# loads exactly these packages.
NATIVE_RUNTIME_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "cpu": (),
    "cuda": (
        "nvidia-cuda-runtime-cu12>=12.9",
        "nvidia-cublas-cu12>=12.9",
        "nvidia-cusolver-cu12>=11.7.5",
        "nvidia-cusparse-cu12>=12.5.10",
        "nvidia-nvjitlink-cu12>=12.9",
    ),
}


@dataclass(frozen=True)
class WheelMetadata:
    path: Path
    name: str
    version: str
    requires_dist: tuple[str, ...]
    requires_python: str | None
    members: tuple[str, ...]


def base_version(root: Path = PROJECT_ROOT) -> str:
    namespace = runpy.run_path(str(root / "src" / "renewable_huber" / "_version.py"))
    return str(namespace["__version__"])


def _project_metadata(path: Path) -> dict[str, object]:
    with path.open("rb") as handle:
        return tomllib.load(handle)["project"]


def native_workspace_version(root: Path = PROJECT_ROOT) -> str:
    with (root / "native" / "Cargo.toml").open("rb") as handle:
        manifest = tomllib.load(handle)
    return str(manifest["workspace"]["package"]["version"])


def check_source_metadata(root: Path = PROJECT_ROOT) -> str:
    """Require one exact version, dependency, and supported Python range."""

    version = base_version(root)
    expected_dependency = f"{BASE_NAME}=={version}"
    errors: list[str] = []
    engine_version = native_workspace_version(root)
    if engine_version != version:
        errors.append(
            f"native/Cargo.toml: workspace engine version {engine_version!r} "
            f"must equal base version {version!r}"
        )

    base_project = _project_metadata(root / "pyproject.toml")
    base_requires_python = base_project.get("requires-python")
    if base_requires_python != SUPPORTED_PYTHON:
        errors.append(
            f"{root / 'pyproject.toml'}: requires-python must be {SUPPORTED_PYTHON!r}, "
            f"got {base_requires_python!r}"
        )

    for kind, (expected_name, _) in NATIVE_PROJECTS.items():
        path = root / "native" / f"python-{kind}" / "pyproject.toml"
        project = _project_metadata(path)
        if project.get("name") != expected_name:
            errors.append(f"{path}: expected project name {expected_name!r}")
        if project.get("version") != version:
            errors.append(f"{path}: version must equal base version {version}")
        dependencies = tuple(str(item) for item in project.get("dependencies", []))
        expected_dependencies = (expected_dependency, *NATIVE_RUNTIME_DEPENDENCIES[kind])
        if dependencies != expected_dependencies:
            errors.append(f"{path}: dependencies must be {list(expected_dependencies)!r}")
        native_requires_python = project.get("requires-python")
        if native_requires_python != SUPPORTED_PYTHON:
            errors.append(
                f"{path}: requires-python must be {SUPPORTED_PYTHON!r}, "
                f"got {native_requires_python!r}"
            )
    if errors:
        raise RuntimeError(
            "Native release source metadata is inconsistent:\n- " + "\n- ".join(errors)
        )
    return version


def read_wheel_metadata(path: Path) -> WheelMetadata:
    with zipfile.ZipFile(path) as archive:
        members = tuple(archive.namelist())
        metadata_members = [name for name in members if name.endswith(".dist-info/METADATA")]
        if len(metadata_members) != 1:
            raise RuntimeError(
                f"{path}: expected one .dist-info/METADATA, found {metadata_members}"
            )
        message = email.message_from_bytes(archive.read(metadata_members[0]))
    return WheelMetadata(
        path=path,
        name=str(message["Name"]),
        version=str(message["Version"]),
        requires_dist=tuple(message.get_all("Requires-Dist", [])),
        requires_python=message.get("Requires-Python"),
        members=members,
    )


def read_sdist_metadata(path: Path) -> tuple[str, str, str | None, tuple[str, ...]]:
    """Return the core metadata and members from one gzipped source distribution."""

    with tarfile.open(path, "r:gz") as archive:
        members = tuple(member.name for member in archive.getmembers())
        metadata_members = [name for name in members if name.endswith("/PKG-INFO")]
        if len(metadata_members) != 1:
            raise RuntimeError(f"{path}: expected one top-level PKG-INFO, found {metadata_members}")
        extracted = archive.extractfile(metadata_members[0])
        if extracted is None:
            raise RuntimeError(f"{path}: unable to read {metadata_members[0]}")
        message = email.message_from_bytes(extracted.read())
    return str(message["Name"]), str(message["Version"]), message.get("Requires-Python"), members


def _normalized_requirement(requirement: str) -> str:
    return "".join(requirement.lower().split())


def _matches_python_requirement(requirement: str | None, expected: str) -> bool:
    if requirement is None:
        return False
    actual = tuple(sorted(part.strip() for part in requirement.split(",")))
    expected_parts = tuple(sorted(part.strip() for part in expected.split(",")))
    return actual == expected_parts


def _check_native_wheel(
    wheel: WheelMetadata,
    *,
    kind: str,
    expected_version: str,
    expected_requires_python: str = SUPPORTED_PYTHON,
) -> list[str]:
    expected_name, module_name = NATIVE_PROJECTS[kind]
    errors: list[str] = []
    if wheel.name != expected_name:
        errors.append(f"{wheel.path.name}: Name is {wheel.name!r}, expected {expected_name!r}")
    if wheel.version != expected_version:
        errors.append(
            f"{wheel.path.name}: Version is {wheel.version!r}, expected {expected_version!r}"
        )
    if not _matches_python_requirement(wheel.requires_python, expected_requires_python):
        errors.append(
            f"{wheel.path.name}: Requires-Python is {wheel.requires_python!r}, "
            f"expected {expected_requires_python!r}"
        )
    exact_requirement = _normalized_requirement(f"{BASE_NAME}=={expected_version}")
    requirements = {_normalized_requirement(value) for value in wheel.requires_dist}
    if exact_requirement not in requirements:
        errors.append(
            f"{wheel.path.name}: missing exact base dependency {BASE_NAME}=={expected_version}"
        )
    for runtime_requirement in NATIVE_RUNTIME_DEPENDENCIES[kind]:
        if _normalized_requirement(runtime_requirement) not in requirements:
            errors.append(f"{wheel.path.name}: missing runtime dependency {runtime_requirement}")
    extensions = [
        member
        for member in wheel.members
        if Path(member).name.startswith(module_name) and Path(member).suffix in {".so", ".pyd"}
    ]
    if not extensions:
        errors.append(f"{wheel.path.name}: missing compiled extension {module_name}")
    elif len(extensions) > 1:
        errors.append(f"{wheel.path.name}: multiple compiled extensions for {module_name}")
    if kind == "cuda":
        # Maturin ships the extension only; NVIDIA supplies all dynamic libraries.
        # Catch versioned sonames and auditwheel-renamed libraries as well as DLLs.
        for member in wheel.members:
            if member not in extensions and re.search(
                r"\.(?:dll|pyd|dylib|so(?:\.\d+)*)$", member, re.IGNORECASE
            ):
                errors.append(f"{wheel.path.name}: unexpected bundled library {member}")
    for legal_name in ("LICENSE", "NOTICE"):
        suffix = f"/licenses/{legal_name}"
        if not any(member.endswith(suffix) for member in wheel.members):
            errors.append(f"{wheel.path.name}: missing {suffix}")
    return errors


def _check_release_matrix(paths: list[Path], kind: str, version: str) -> list[str]:
    """One wheel for each promised Python/ABI and platform, not just a count."""
    targets = RELEASE_TARGETS[kind]
    missing = {(cp, target) for cp in RELEASE_PYTHONS for target in targets}
    errors = []
    prefix = f"renewable_huber_native_{kind}-{version}-"
    for path in paths:
        name = path.name
        fields = name.removeprefix(prefix).removesuffix(".whl").split("-")
        if not name.startswith(prefix) or len(fields) != 3:
            errors.append(f"unexpected {kind} wheel name: {name}")
            continue
        cp, abi, platform = fields
        match = next((t for t, pattern in targets.items() if re.fullmatch(pattern, platform)), None)
        if cp != abi or cp not in RELEASE_PYTHONS or match is None:
            errors.append(f"unexpected {kind} wheel tags: {name}")
        elif (cp, match) not in missing:
            errors.append(f"duplicate {kind} target: {cp} {match}")
        else:
            missing.remove((cp, match))
    errors.extend(f"missing {kind} target: {cp} {target}" for cp, target in sorted(missing))
    return errors


def check_wheel_set(
    *,
    base_dir: Path,
    cpu_dir: Path,
    cuda_dir: Path,
    expected_cpu: int | None = None,
    expected_cuda: int | None = None,
    release_matrix: bool = False,
    root: Path = PROJECT_ROOT,
) -> dict[str, int | str]:
    """Validate names, versions, dependencies, native modules, and artifact counts."""

    version = check_source_metadata(root)
    base_wheels = sorted(base_dir.glob("renewable_huber-*.whl"))
    base_sdists = sorted(base_dir.glob("renewable_huber-*.tar.gz"))
    cpu_wheels = sorted(cpu_dir.glob("renewable_huber_native_cpu-*.whl"))
    cuda_wheels = sorted(cuda_dir.glob("renewable_huber_native_cuda-*.whl"))
    errors: list[str] = []
    if len(base_wheels) != 1:
        errors.append(f"expected one base wheel, found {len(base_wheels)} in {base_dir}")
    if len(base_sdists) != 1:
        errors.append(f"expected one base sdist, found {len(base_sdists)} in {base_dir}")
    if expected_cpu is not None and len(cpu_wheels) != expected_cpu:
        errors.append(f"expected {expected_cpu} CPU wheels, found {len(cpu_wheels)}")
    if expected_cuda is not None and len(cuda_wheels) != expected_cuda:
        errors.append(f"expected {expected_cuda} CUDA wheels, found {len(cuda_wheels)}")
    if release_matrix:
        errors.extend(_check_release_matrix(cpu_wheels, "cpu", version))
        errors.extend(_check_release_matrix(cuda_wheels, "cuda", version))
        expected_base = {
            f"renewable_huber-{version}-py3-none-any.whl",
            f"renewable_huber-{version}.tar.gz",
        }
        if {path.name for path in base_dir.iterdir()} != expected_base:
            errors.append("base release must contain only the matching universal wheel and sdist")
        for directory, wheels in ((cpu_dir, cpu_wheels), (cuda_dir, cuda_wheels)):
            if set(directory.iterdir()) != set(wheels):
                errors.append(f"unexpected files in {directory}")

    if len(base_wheels) == 1:
        base = read_wheel_metadata(base_wheels[0])
        if base.name != BASE_NAME or base.version != version:
            errors.append(
                f"{base.path.name}: expected {BASE_NAME} {version}, got {base.name} {base.version}"
            )
        if not _matches_python_requirement(base.requires_python, SUPPORTED_PYTHON):
            errors.append(
                f"{base.path.name}: Requires-Python is {base.requires_python!r}, "
                f"expected {SUPPORTED_PYTHON!r}"
            )
    if len(base_sdists) == 1:
        sdist_name, sdist_version, sdist_requires_python, sdist_members = read_sdist_metadata(
            base_sdists[0]
        )
        if sdist_name != BASE_NAME or sdist_version != version:
            errors.append(
                f"{base_sdists[0].name}: expected {BASE_NAME} {version}, "
                f"got {sdist_name} {sdist_version}"
            )
        if not _matches_python_requirement(sdist_requires_python, SUPPORTED_PYTHON):
            errors.append(
                f"{base_sdists[0].name}: Requires-Python is {sdist_requires_python!r}, "
                f"expected {SUPPORTED_PYTHON!r}"
            )
        for legal_name in ("LICENSE", "NOTICE"):
            if not any(member.endswith(f"/{legal_name}") for member in sdist_members):
                errors.append(f"{base_sdists[0].name}: missing top-level {legal_name}")
    for path in cpu_wheels:
        errors.extend(
            _check_native_wheel(
                read_wheel_metadata(path),
                kind="cpu",
                expected_version=version,
                expected_requires_python=SUPPORTED_PYTHON,
            )
        )
    for path in cuda_wheels:
        errors.extend(
            _check_native_wheel(
                read_wheel_metadata(path),
                kind="cuda",
                expected_version=version,
                expected_requires_python=SUPPORTED_PYTHON,
            )
        )

    all_names = [path.name for path in [*base_wheels, *base_sdists, *cpu_wheels, *cuda_wheels]]
    duplicates = sorted({name for name in all_names if all_names.count(name) > 1})
    if duplicates:
        errors.append(f"duplicate artifact filenames: {duplicates}")
    if errors:
        raise RuntimeError("Native release artifacts failed validation:\n- " + "\n- ".join(errors))
    return {
        "version": version,
        "requires_python": SUPPORTED_PYTHON,
        "base_wheels": len(base_wheels),
        "base_sdists": len(base_sdists),
        "cpu_wheels": len(cpu_wheels),
        "cuda_wheels": len(cuda_wheels),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--cpu-dir", type=Path)
    parser.add_argument("--cuda-dir", type=Path)
    parser.add_argument("--expected-cpu", type=int)
    parser.add_argument("--expected-cuda", type=int)
    parser.add_argument("--release-matrix", action="store_true")
    args = parser.parse_args(argv)
    if args.source_only:
        version = check_source_metadata()
        print(
            f"Native source metadata is consistent for {version} "
            f"(requires-python: {SUPPORTED_PYTHON})."
        )
        return 0
    missing = [name for name in ("base_dir", "cpu_dir", "cuda_dir") if getattr(args, name) is None]
    if missing:
        parser.error("wheel-set validation requires --base-dir, --cpu-dir, and --cuda-dir")
    result = check_wheel_set(
        base_dir=args.base_dir,
        cpu_dir=args.cpu_dir,
        cuda_dir=args.cuda_dir,
        expected_cpu=args.expected_cpu,
        expected_cuda=args.expected_cuda,
        release_matrix=args.release_matrix,
    )
    print(
        (
            "Validated release {version} (requires-python: {requires_python}): "
            "base wheel={base_wheels}, sdist={base_sdists}, CPU={cpu_wheels}, CUDA={cuda_wheels}"
        ).format(**result)
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
