#!/usr/bin/env python3
"""Relink the configured native probe to a new path, preserving running binaries.

Uses the configured CMake Makefile and complete link line. It does not replace
gfsim_core, change compilation flags, or truncate the executable of a live run.
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shlex
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssm", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    build = a.ssm.resolve() / "build"
    output = a.output.resolve()
    if output.exists():
        raise ValueError(
            "use a fresh output path; a running executable must not be overwritten"
        )
    link = shlex.split((build / "CMakeFiles/wse_ssm_probe.dir/link.txt").read_text())
    objects = [word for word in link if word.endswith(".o")]
    if len(objects) != 1:
        raise ValueError("unexpected configured probe object list")
    compile_command = [
        "make",
        "-f",
        "CMakeFiles/wse_ssm_probe.dir/build.make",
        objects[0],
    ]
    subprocess.run(compile_command, cwd=build, check=True)
    link[link.index("-o") + 1] = str(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(link, cwd=build, check=True)
    if platform.system() == "Darwin":
        subprocess.run(["codesign", "-f", "-s", "-", str(output)], check=True)
    dependency_file = build / (objects[0] + ".d")
    dependencies = shlex.split(
        dependency_file.read_text().replace("\\\n", " ").split(":", 1)[1]
    )
    configuration = sorted((a.ssm / "configs").glob("*"))
    configuration += sorted(build.rglob("adapter_*_config.h"))
    record = {
        "schema_version": "wse-native-build-2",
        "compile": compile_command,
        "link": link,
        "build_directory": str(build),
        "binary_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "linked_archives": {
            word: hashlib.sha256(Path(word).read_bytes()).hexdigest()
            for word in link
            if word.endswith(".a")
        },
        "probe_translation_unit_inputs": {
            str(Path(word).resolve()): hashlib.sha256(
                Path(word).read_bytes()
            ).hexdigest()
            for word in sorted(set(dependencies))
        },
        "ssm_configuration_inputs": {
            str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in configuration
            if path.is_file()
        },
        "configured_flags_sha256": hashlib.sha256(
            (build / "CMakeFiles/wse_ssm_probe.dir/flags.make").read_bytes()
        ).hexdigest(),
    }
    output.with_suffix(".build.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
