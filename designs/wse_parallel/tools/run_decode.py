#!/usr/bin/env python3
"""Reproducible bring-up runner; full decode fails explicitly until coverage exists."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
WORKSPACE = REPO.parent
SSM_REV = "e3e9511f3f875a55af245ca791b9a2be5a93d0c6"
PYPTO_REV = "fe82cf26536ba1b75ad7957ede33ec9d37fb7c2f"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def command(args, argv, name, env=None):
    args.output.mkdir(parents=True, exist_ok=True)
    argv = [str(x) for x in argv]
    begin = time.monotonic()
    log = args.output / (name + ".log")
    with log.open("w") as out:
        result = subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT, env=env)
    receipt = {
        "argv": argv,
        "cwd": os.getcwd(),
        "exit_code": result.returncode,
        "host_seconds": time.monotonic() - begin,
        "log": str(log),
        "sha256": digest(log),
    }
    with (args.output / "commands.jsonl").open("a") as out:
        out.write(json.dumps(receipt) + "\n")
    if result.returncode:
        raise RuntimeError(f"{name} exited {result.returncode}; see {log}")


def pinned(path, revision):
    actual = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != revision:
        raise ValueError(f"{path}: expected {revision}, got {actual}")
    return actual


def tools(args):
    root = WORKSPACE / ".wse-toolchains"
    cmake = (
        args.cmake
        or shutil.which("cmake")
        or str(root / "cmake-4.4.4-macos-universal/CMake.app/Contents/bin/cmake")
    )
    return root, cmake


def build(args):
    root, cmake = tools(args)
    ssm = args.deps_root / "ssm"
    pypto = args.deps_root / "pypto"
    pinned(ssm, SSM_REV)
    pinned(pypto, PYPTO_REV)
    patch = PROJECT / "cosim/patches/ssm-external-store-and-darwin.patch"
    event_patch = PROJECT / "cosim/patches/ssm-event-waits.patch"
    for item in [patch, event_patch]:
        reverse = subprocess.run(
            ["git", "-C", str(ssm), "apply", "--reverse", "--check", str(item)],
            capture_output=True,
        )
        if reverse.returncode:
            command(
                args, ["git", "-C", ssm, "apply", "--check", item], item.stem + "-check"
            )
            command(args, ["git", "-C", ssm, "apply", item], item.stem + "-apply")
    host = []
    env = os.environ.copy()
    if platform.system() == "Darwin":
        clang = root / "LLVM-22.1.8-macOS-ARM64/bin"
        sdk = (
            root
            / "apple-sdk/Payload/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk"
        )
        host = [
            f"-DCMAKE_CXX_COMPILER={clang/'clang++'}",
            f"-DCMAKE_C_COMPILER={clang/'clang'}",
            f"-DCMAKE_OSX_SYSROOT={sdk}",
        ]
        env.update(
            CC=str(clang / "clang"),
            CXX=str(clang / "clang++"),
            CFLAGS=f"-isysroot {sdk}",
        )
    python = args.deps_root / "venv/bin/python"
    nanobind = subprocess.check_output(
        [str(python), "-m", "nanobind", "--cmake_dir"], text=True
    ).strip()
    command(
        args,
        [
            cmake,
            "-S",
            pypto,
            "-B",
            pypto / "build",
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython_EXECUTABLE={python}",
            f"-Dnanobind_DIR={nanobind}",
            *host,
        ],
        "pypto-configure",
        env,
    )
    env["CMAKE_BUILD_PARALLEL_LEVEL"] = "4"
    command(args, [cmake, "--build", pypto / "build", "-j", "4"], "pypto-build", env)
    if platform.system() == "Darwin":
        for extension in (pypto / "python/pypto").glob("pypto_core*.so"):
            command(args, ["codesign", "-f", "-s", "-", extension], "pypto-sign")
    command(
        args,
        [
            cmake,
            "-S",
            PROJECT,
            "-B",
            args.network_build,
            "-DCMAKE_BUILD_TYPE=Release",
            *host,
        ],
        "wse-configure",
    )
    command(args, [cmake, "--build", args.network_build, "-j", "4"], "wse-build")
    if platform.system() == "Darwin":
        for name in ("wse_parallel_runner", "wse_parallel_persistent_test"):
            command(
                args,
                ["codesign", "-f", "-s", "-", args.network_build / name],
                "sign-" + name,
            )
    command(
        args,
        [
            cmake,
            "-S",
            ssm,
            "-B",
            ssm / "build",
            "-DBUILD_GFSIM_CORE=ON",
            "-DBUILD_TESTS=OFF",
            "-DWARNINGS_AS_ERRORS=OFF",
            "-DCMAKE_POLICY_VERSION_MINIMUM=3.10",
            f"-DPYTHON_EXECUTABLE={python}",
            f"-DCMAKE_PREFIX_PATH={root/'libelf-bottle/libelf/0.8.13_1'}",
            f"-DCMAKE_PROJECT_INCLUDE={PROJECT/'cosim/attach.cmake'}",
            f"-DWSE_DECODE_DIR={PROJECT}",
            f"-DWSE_NETWORK_BUILD={args.network_build}",
            *host,
        ],
        "ssm-configure",
    )
    command(
        args,
        [
            cmake,
            "--build",
            ssm / "build",
            "--target",
            "wse_ssm_probe",
            "wse_tlsu_contract_test",
            "gfsim_core_factory_test",
            "gfsim_core_boot_test",
            "gfsim_core_wrapper_test",
            "gfsim_core_port_test",
            "-j",
            "4",
        ],
        "ssm-build",
    )
    if platform.system() == "Darwin":
        for name in [
            "wse_ssm_probe",
            "wse_tlsu_contract_test",
            "gfsim_core_factory_test",
            "gfsim_core_boot_test",
            "gfsim_core_wrapper_test",
            "gfsim_core_port_test",
        ]:
            command(
                args, ["codesign", "-f", "-s", "-", ssm / "bin" / name], "sign-" + name
            )
    ctest = str(Path(cmake).with_name("ctest"))
    command(
        args,
        [
            ctest,
            "--test-dir",
            args.network_build,
            "-R",
            "^wse_parallel_",
            "--output-on-failure",
        ],
        "wse-tests",
    )
    command(
        args,
        [
            ctest,
            "--test-dir",
            ssm / "build",
            "-R",
            "^(gfsim_core_(factory|boot|wrapper|port)|wse_tlsu_contract)$",
            "--output-on-failure",
        ],
        "ssm-tests",
    )
    compiler = (
        root / "LLVM-22.1.8-macOS-ARM64/bin/clang++"
        if platform.system() == "Darwin"
        else Path(shutil.which("c++"))
    )
    write(
        args.output / "toolchain.json",
        {
            "host": platform.platform(),
            "cmake_version": subprocess.check_output(
                [str(cmake), "--version"], text=True
            ).strip(),
            "compiler_version": subprocess.check_output(
                [str(compiler), "--version"], text=True
            ).strip(),
            "python_version": subprocess.check_output(
                [str(python), "--version"], text=True
            ).strip(),
            "python_packages": subprocess.check_output(
                [str(python), "-m", "pip", "freeze"], text=True
            ).splitlines(),
            "ssm_patch_sha256": digest(patch),
            "ssm_event_wait_patch_sha256": digest(event_patch),
            "build_cache_sha256": {
                str(path): digest(path)
                for path in [
                    ssm / "build/CMakeCache.txt",
                    pypto / "build/CMakeCache.txt",
                    args.network_build / "CMakeCache.txt",
                ]
            },
            "library_sha256": {
                str(path): digest(path)
                for path in [
                    args.network_build / "libwse_parallel.a",
                    args.network_build / "gfsim/libgfsim.a",
                ]
            },
        },
    )


def model_audit(args):
    from audit_model import audit

    audit(
        args.deps_root / "model",
        args.deps_root / "model-headers",
        args.config,
        args.output / "model",
        args.batch_size,
        args.context_len,
        args.decode_steps,
    )


def coverage(args):
    operators = [
        "embedding",
        "mHC",
        "rms_norm",
        "q_kv_projection",
        "compression",
        "rope",
        "swa",
        "indexer",
        "candidate",
        "topk",
        "sparse_attention",
        "output_projection",
        "router",
        "moe_dispatch",
        "routed_expert",
        "moe_combine",
        "shared_expert",
        "engram",
        "lm_head",
        "token_selection",
        "fp4_pack_dequant",
        "fp8_quant_dequant",
    ]
    value = {
        "schema_version": "wse-operator-coverage-1",
        "full_decode_passed": False,
        "ssm_executed": [],
        "decode_operators": [
            {"op": op, "status": "full_shape_execution_not_validated"}
            for op in operators
        ],
        "acceptance_cases": [
            {"case": "small_B8_S127_steps3", "status": "NOT_RUN_UNSUPPORTED"},
            {"case": "full_B1_S127_steps3", "status": "NOT_RUN_UNSUPPORTED"},
            {"case": "full_B8_S127_steps1", "status": "NOT_RUN_UNSUPPORTED"},
        ],
        "analytical_kernel_durations_used": False,
        "fast_modes_used": False,
        "proof_scope": "this run only; source availability and other diagnostic runs are not execution evidence for this bundle",
    }
    if args.scope in {
        "layer0-fp32",
        "layer0-ep8-fp32",
        "layer2-ep8-mixed",
        "decode40-mixed",
    }:
        partial = {
            "mHC",
            "rms_norm",
            "q_kv_projection",
            "rope",
            "swa",
            "sparse_attention",
            "output_projection",
            "router",
            "topk",
            "routed_expert",
            "moe_combine",
            "shared_expert",
        }
        if args.scope in {"layer2-ep8-mixed", "decode40-mixed"}:
            partial.update({"compression", "indexer", "fp4_pack_dequant"})
        decision_file = args.output / "bundle/decision.json"
        declared = (
            json.loads(decision_file.read_text()) if decision_file.exists() else {}
        )
        if any(
            "FP8" in str(declared.get(key, ""))
            for key in ("moe_precision", "swa_precision")
        ):
            partial.add("fp8_quant_dequant")
        if args.scope in {"layer0-ep8-fp32", "layer2-ep8-mixed", "decode40-mixed"}:
            partial.add("moe_dispatch")
        if args.scope == "decode40-mixed":
            partial.update(
                {
                    "embedding",
                    "engram",
                    "lm_head",
                    "token_selection",
                    "fp8_quant_dequant",
                    "candidate",
                }
            )
        summary_path = args.output / "execution.summary.json"
        native = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        event_check = args.output / "verification.json"
        numeric_check = args.output / "validation.json"
        verified = json.loads(event_check.read_text()) if event_check.exists() else {}
        numeric = (
            json.loads(numeric_check.read_text()) if numeric_check.exists() else {}
        )
        executed = (
            native.get("numeric_equal")
            and native.get("drained")
            and native.get("stop_code") == 0
            and verified.get("passed") is True
            and (numeric.get("pass") is True or numeric.get("passed") is True)
        )
        value["lowered_operators"] = [
            {
                "op": op,
                "status": (
                    "executed diagnostic; exact dtypes in bundle; see validation.json"
                    if executed
                    else "lowered; execution acceptance pending"
                ),
                "kernel": "core*/kernel.elf",
                "scope": args.scope + ", recorded functional decisions",
            }
            for op in sorted(partial)
        ]
        value["ssm_executed"] = value["lowered_operators"] if executed else []
        value["raw_events_sha256"] = verified.get("raw_events_sha256")
        if decision_file.exists():
            value["declared_configuration"] = {
                key: declared.get(key)
                for key in (
                    "precision",
                    "moe_precision",
                    "swa_precision",
                    "routed_expert_count",
                    "intra_card_tp",
                    "instantiated_cores",
                    "batch_size",
                    "decode_steps",
                )
            }
        for item in value["decode_operators"]:
            if item["op"] in partial:
                item["status"] = (
                    args.scope + "; checkpoint precision and full decode pending"
                )
        value["stage_gate"] = args.scope + "; not full-model acceptance"
        value["diagnostic_execution_passed"] = bool(executed)
    elif args.scope == "probe":
        check_path = args.output / "verification.json"
        if (
            check_path.exists()
            and json.loads(check_path.read_text()).get("passed") is True
        ):
            value["ssm_executed"] = [
                {
                    "op": "FP32 scalar GEMM",
                    "scope": "probe only",
                    "kernel": "core*/kernel.elf",
                    "status": "verified in this run",
                }
            ]
    write(args.output / "operator_coverage.json", value)
    return value


def export(args):
    if args.packed_swa and args.scope not in {"decode40-mixed", "layer2-ep8-mixed"}:
        raise ValueError(
            "packed SWA export requires layer2-ep8-mixed or decode40-mixed"
        )
    if args.quantized_moe and args.scope not in {"decode40-mixed", "layer2-ep8-mixed"}:
        raise ValueError(
            "quantized MoE export requires layer2-ep8-mixed or decode40-mixed"
        )
    if args.scope == "decode40-mixed":
        if (
            args.batch_size not in (1, 8)
            or args.context_len != 127
            or args.decode_steps not in (1, 3)
            or args.cores != 8 * args.tensor_parallel
        ):
            raise ValueError(
                "reduced 40-layer diagnostic requires B1/B8, S127, steps1/3, cores=8*TP"
            )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(args.deps_root / "pypto/python")
        if args.origin_bundle:
            sys.path.insert(0, str(PROJECT / "kernels"))
            from partition_graph import export as repartition

            decision = json.loads((args.origin_bundle / "decision.json").read_text())
            expected = {
                "batch_size": args.batch_size,
                "context_len": args.context_len,
                "decode_steps": args.decode_steps,
                "seed": args.seed,
                "intra_card_tp": args.tensor_parallel,
                "sram_placement": args.sram_placement,
                "routed_expert_count": args.experts,
            }
            if any(decision.get(k) != v for k, v in expected.items()):
                raise ValueError("resume configuration differs from origin decision")
            if ("FP4" in decision.get("moe_precision", "")) != args.quantized_moe:
                raise ValueError("resume MoE precision differs")
            if ("packed FP8" in decision.get("swa_precision", "")) != args.packed_swa:
                raise ValueError("resume SWA precision differs")
            repartition(
                args.origin_bundle, args.output / "bundle", args.deps_root / "ssm"
            )
        else:
            command(
                args,
                [
                    args.deps_root / "venv/bin/python",
                    PROJECT
                    / (
                        "tests/reduced_decode_pipeline.py"
                        if args.batch_size == 1
                        else "tests/batched_decode_pipeline.py"
                    ),
                    "--ssm",
                    args.deps_root / "ssm",
                    "--output",
                    args.output,
                    "--context-len",
                    args.context_len,
                    "--steps",
                    args.decode_steps,
                    "--seed",
                    args.seed,
                    "--tensor-parallel",
                    args.tensor_parallel,
                    "--sram-placement",
                    args.sram_placement,
                    "--experts",
                    args.experts,
                    *(
                        ["--export-only"]
                        if args.batch_size == 1
                        else ["--stage", "export"]
                    ),
                    *(["--quantized-moe"] if args.quantized_moe else []),
                    *(["--packed-swa"] if args.packed_swa else []),
                ],
                "export-decode40",
                env,
            )
        bundle = args.output / "bundle"
        shutil.copyfile(args.config, bundle / "hardware_config.json")
        hashes = json.loads((bundle / "hashes.json").read_text())
        hashes["hardware_config.json"] = digest(bundle / "hardware_config.json")
        write(bundle / "hashes.json", hashes)
        write(
            bundle / "run.json",
            {
                "schema_version": "wse-run-bundle-1",
                "scope": args.scope,
                "cores": args.cores,
                "intra_card_tp": args.tensor_parallel,
                "sram_placement": args.sram_placement,
                "routed_expert_count": args.experts,
                "batch_size": args.batch_size,
                "context_len": args.context_len,
                "decode_steps": args.decode_steps,
                "seed": args.seed,
                "pypto_revision": PYPTO_REV,
                "ssm_revision": SSM_REV,
                "files": hashes,
            },
        )
        return
    if args.scope in {"layer0-fp32", "layer0-ep8-fp32", "layer2-ep8-mixed"}:
        expected_cores = (
            8 * args.tensor_parallel
            if args.scope in {"layer0-ep8-fp32", "layer2-ep8-mixed"}
            else 1
        )
        if (
            args.batch_size != 1
            or args.decode_steps != 1
            or args.cores != expected_cores
        ):
            raise ValueError(
                "single-layer scope requires B1, steps1 and cores=8*TP for EP8"
            )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(args.deps_root / "pypto/python")
        command(
            args,
            [
                args.deps_root / "venv/bin/python",
                PROJECT
                / (
                    "tests/source_layer_pipeline.py"
                    if args.scope == "layer2-ep8-mixed"
                    else "tests/layer_pipeline.py"
                ),
                "--ssm",
                args.deps_root / "ssm",
                "--output",
                args.output / "frontend" if expected_cores > 1 else args.output,
                "--position",
                args.context_len,
                "--seed",
                args.seed,
                "--stage",
                "export",
                *(
                    [
                        "--tensor-parallel",
                        args.tensor_parallel,
                        "--experts",
                        args.experts,
                    ]
                    if args.scope == "layer2-ep8-mixed"
                    else []
                ),
                *(["--quantized-moe"] if args.quantized_moe else []),
                *(["--packed-swa"] if args.packed_swa else []),
            ],
            "export-layer",
            env,
        )
        bundle = args.output / "bundle"
        if expected_cores > 1:
            command(
                args,
                [
                    args.deps_root / "venv/bin/python",
                    PROJECT / "kernels/partition_graph.py",
                    "--source",
                    args.output / "frontend/bundle",
                    "--output",
                    bundle,
                    "--ssm",
                    args.deps_root / "ssm",
                ],
                "partition-ep8",
                env,
            )
        shutil.copyfile(args.config, bundle / "hardware_config.json")
        hashes = json.loads((bundle / "hashes.json").read_text())
        hashes["hardware_config.json"] = digest(bundle / "hardware_config.json")
        write(bundle / "hashes.json", hashes)
        write(
            bundle / "run.json",
            {
                "schema_version": "wse-run-bundle-1",
                "scope": args.scope,
                "cores": expected_cores,
                "intra_card_tp": args.tensor_parallel,
                "routed_expert_count": args.experts,
                "seed": args.seed,
                "pypto_revision": PYPTO_REV,
                "ssm_revision": SSM_REV,
                "files": hashes,
            },
        )
        return
    if args.scope != "probe":
        coverage(args)
        raise RuntimeError(
            "full decode has no complete device lowering; operator_coverage.json records missing stages"
        )
    # Re-exec the same exporter under the pinned PyPTO environment; no live
    # Python objects survive into the simulator process.
    env = os.environ.copy()
    env["PYTHONPATH"] = str(args.deps_root / "pypto/python")
    command(
        args,
        [
            args.deps_root / "venv/bin/python",
            __file__,
            "export-probe-internal",
            "--deps-root",
            args.deps_root,
            "--config",
            args.config,
            "--output",
            args.output,
            "--cores",
            args.cores,
            "--seed",
            args.seed,
            "--scope",
            "probe",
        ],
        "export",
        env,
    )


def export_internal(args):
    sys.path.insert(0, str(PROJECT / "frontend"))
    sys.path.insert(0, str(PROJECT / "kernels"))
    from gemm_probe import GemmProbe
    from lower_probe import lower

    pinned(args.deps_root / "pypto", PYPTO_REV)
    bundle = args.output / "bundle"
    if bundle.exists():
        raise ValueError(
            "export requires a fresh bundle directory; use simulate/render to reuse it"
        )
    bundle.mkdir(parents=True)
    shutil.copyfile(args.config, bundle / "hardware_config.json")
    operations = []
    for core in range(args.cores):
        lower(
            GemmProbe,
            args.deps_root / "ssm",
            bundle / f"core{core}",
            args.seed + core,
            core,
        )
        metadata = json.loads((bundle / f"core{core}/bundle.json").read_text())
        operations.append(
            {
                "op_id": f"core{core}:gemm:0",
                "kernel_id": f"core{core}:kernel",
                "core_id": core,
                "opcode": "tensor.matmul",
                "shape": metadata["shape"],
                "logical_dtype": "FP32",
                "storage_dtype": "FP32",
                "dependencies": [],
                "inputs": metadata["inputs"],
                "output": metadata["output"],
                "ir": f"core{core}/ir.py",
                "elf": f"core{core}/kernel.elf",
                "kernel_parameters": "addresses embedded from validated IR lowering; no runtime argument block",
                "release": "initialization_complete",
                "completion": "normal HALT and all transactions drained",
            }
        )
    write(
        bundle / "workload.json",
        {
            "schema_version": "wse-probe-workload-1",
            "scope": "probe_only",
            "clock_tick_ns": "1/66",
            "core_period_ticks": 40,
            "noc_period_ticks": 33,
            "operations": operations,
            "dynamic_decode_control": "unsupported",
            "initial_state": "binary inputs plus zero-initialized 1 MiB external backing; expected.bin is oracle only",
        },
    )
    write(
        bundle / "run.json",
        {
            "schema_version": "wse-run-bundle-1",
            "scope": "probe",
            "cores": args.cores,
            "seed": args.seed,
            "pypto_revision": PYPTO_REV,
            "ssm_revision": SSM_REV,
            "files": {
                str(p.relative_to(bundle)): digest(p)
                for p in sorted(bundle.rglob("*"))
                if p.is_file()
            },
        },
    )


def validate_bundle(args):
    root = args.bundle or args.output / "bundle"
    run = json.loads((root / "run.json").read_text())
    if run.get("scope") == args.scope and args.scope in {
        "layer0-fp32",
        "layer0-ep8-fp32",
        "layer2-ep8-mixed",
        "decode40-mixed",
    }:
        sys.path.insert(0, str(PROJECT / "kernels"))
        if args.scope in {"layer0-ep8-fp32", "layer2-ep8-mixed", "decode40-mixed"}:
            from validate_partition import validate
        else:
            from validate_graph import validate

        write(args.output / "bundle_validation.json", validate(root))
        if run["files"] != json.loads((root / "hashes.json").read_text()):
            raise ValueError("inconsistent bundle hashes")
        return root, run
    if run["scope"] != "probe" or run["schema_version"] != "wse-run-bundle-1":
        raise ValueError("unsupported bundle schema/scope")
    if not {"workload.json", "hardware_config.json"}.issubset(run["files"]):
        raise ValueError("missing workload or hardware configuration hash")
    for name, expected in run["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or digest(path) != expected:
            raise ValueError(f"bundle missing/tampered file: {name}")
    for core in range(run["cores"]):
        required = {
            f"core{core}/{name}"
            for name in [
                "kernel.elf",
                "ir.py",
                "instructions.json",
                "bundle.json",
                "a.bin",
                "b.bin",
                "expected.bin",
                "code_size.txt",
            ]
        }
        if not required.issubset(run["files"]):
            raise ValueError("missing required bundle artifact hash")
        if (root / f"core{core}/kernel.elf").read_bytes()[:4] != b"\x7fELF":
            raise ValueError("missing ELF")
        instructions = json.loads((root / f"core{core}/instructions.json").read_text())
        allowed = {
            "OP_BSTART_FALL",
            "OP_BSTOP",
            "OP_LUI",
            "OP_ADDI",
            "OP_LWI",
            "OP_FMUL",
            "OP_FADD",
            "OP_SWI",
        }
        if not instructions or any(i["opcode"] not in allowed for i in instructions):
            raise ValueError("unsupported opcode in restricted probe lowering")
    workload = json.loads((root / "workload.json").read_text())
    if (
        workload["schema_version"] != "wse-probe-workload-1"
        or len(workload["operations"]) != run["cores"]
    ):
        raise ValueError("unsupported workload schema or operation count")
    seen = set()
    for op in workload["operations"]:
        if (
            op["opcode"] != "tensor.matmul"
            or op["op_id"] in seen
            or not set(op["dependencies"]).issubset(seen)
            or op["dependencies"]
        ):
            raise ValueError(
                "unknown op, duplicate ID, dangling dependency or unsupported loop"
            )
        if op["logical_dtype"] != "FP32" or op["storage_dtype"] != "FP32":
            raise ValueError("undeclared precision conversion")
        for item in op["inputs"] + [op["output"]]:
            size = item.get(
                "bytes",
                (
                    (root / f"core{op['core_id']}" / item["file"]).stat().st_size
                    if "file" in item
                    else 0
                ),
            )
            if item["address"] < 0 or item["address"] + size > 1 << 20:
                raise ValueError("tensor range outside probe backing")
        seen.add(op["op_id"])
    return root, run


def simulate(args):
    if args.scope not in {
        "probe",
        "layer0-fp32",
        "layer0-ep8-fp32",
        "layer2-ep8-mixed",
        "decode40-mixed",
    }:
        coverage(args)
        raise RuntimeError(
            "ssm-coupled full decode is not implemented; refusing estimated replacement"
        )
    binary = args.simulator_binary or args.deps_root / "ssm/bin/wse_ssm_probe"
    bundle, run = validate_bundle(args)
    binary_hash = digest(binary)
    build_record = binary.with_suffix(".build.json")
    if build_record.exists():
        frozen_build = json.loads(build_record.read_text())
        if frozen_build["binary_sha256"] != binary_hash:
            raise ValueError("native binary differs from its build record")
        write(args.output / "native_build.json", frozen_build)
    launch_sources = {
        str(p.relative_to(PROJECT)): digest(p)
        for p in sorted(PROJECT.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }
    write(
        args.output / "launch.json",
        {
            "schema_version": "wse-native-launch-1",
            "binary_sha256": binary_hash,
            "bundle_manifest_sha256": digest(bundle / "run.json"),
            "native_build_sha256": (
                digest(build_record) if build_record.exists() else None
            ),
            "launch_source_snapshot": launch_sources,
            "source_snapshot_is_binary_build_proof": False,
        },
    )
    env = os.environ.copy()
    if args.native_trace:
        env["GFSIM_CORE_TRACE_PREFIX"] = str(args.output / "ssm")
        env["GFSIM_CORE_TRACE_IDS"] = args.trace_cores
        env["GFSIM_CORE_TRACE_WINDOW"] = args.trace_window
    command(
        args,
        [
            binary,
            bundle,
            args.output / "execution",
            args.latency_ticks,
            args.workers,
            run["cores"],
        ]
        + ([args.scheduler] if args.scheduler != "cycle" else []),
        "simulate",
        env,
    )
    manifest = {
        "schema_version": "wse-run-manifest-1",
        "scope": args.scope,
        "hardware_config_sha256": digest(bundle / "hardware_config.json"),
        "model_revision": json.loads((bundle / "hardware_config.json").read_text())[
            "model_revision"
        ],
        "pypto_revision": pinned(args.deps_root / "pypto", PYPTO_REV),
        "ssm_revision": pinned(args.deps_root / "ssm", SSM_REV),
        "gfsim_revision": pinned(
            REPO / ".gfsim-parallel-src", "cc833bf4003aac17f0177067e70ecaffaf0d54c3"
        ),
        "wse_base_revision": "17654cdfde8df48d1a37e005b16d18e7d672f881",
        "wse_head_revision": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip(),
        "branch": subprocess.check_output(
            ["git", "-C", str(REPO), "branch", "--show-current"], text=True
        ).strip(),
        "binary_sha256": binary_hash,
        "binary_path": str(binary),
        "bundle": str(bundle),
        "bundle_manifest_sha256": digest(bundle / "run.json"),
        "ssm_patch_sha256": digest(
            PROJECT / "cosim/patches/ssm-external-store-and-darwin.patch"
        ),
        "ssm_event_wait_patch_sha256": digest(
            PROJECT / "cosim/patches/ssm-event-waits.patch"
        ),
        "scheduler": args.scheduler,
        "core_timing_model": {
            "active_kernels": "ssm_cycle",
            "serialized_dependency_wait": (
                "event_sleep" if args.scheduler == "cost-event" else "ssm_cycle"
            ),
            "approximate": args.scheduler == "cost-event",
            "core_cycle_counter_excludes_sleep": args.scheduler == "cost-event",
            "physical_time_source": "execution.summary.json:model_ticks",
            "sleep_accounting": (
                "execution.sleep.jsonl" if args.scheduler == "cost-event" else None
            ),
        },
        "active_core_overrides": {
            "core.soc_enable": True,
            "core.soc_private_external": True,
            "core.threadCount": 1,
            "core.stdPeCount": 1,
            "core.cube_core_num": 1,
            "core.vec_core_num": 1,
            "core.wrapper_sram_bytes": 100000000,
            "core.soc_random": False,
        },
        "actual_topology": {
            "cores": run["cores"],
            "routers": 3,
            "sram_ports": 1,
            "sram_backing_bytes": 64 << 20,
            "outstanding_transactions": 8,
            "core_period_ticks": 40,
            "noc_period_ticks": 33,
            "sram_bandwidth_bytes_s": 1000000000000,
            "sram_service_policy": "nonpipelined first latency plus byte serialization rounded to NoC edge",
        },
        "native_trace": {
            "enabled": args.native_trace,
            "core_ids": args.trace_cores,
            "cycle_window": args.trace_window,
        },
        "workers": args.workers,
        "sram_latency_ticks": args.latency_ticks,
        "host": platform.platform(),
        "python": sys.version,
        "sources_sha256": launch_sources,
        "source_snapshot_phase": "before native launch; binary build inputs in native_build.json",
        "native_build_sha256": (
            digest(args.output / "native_build.json") if build_record.exists() else None
        ),
        "runtime_core_config_sha256": (
            digest(args.output / "execution.core_config.json")
            if (args.output / "execution.core_config.json").exists()
            else None
        ),
        "ssm_configs_sha256": {
            p.name: digest(p)
            for p in sorted((args.deps_root / "ssm/configs").glob("*.toml"))
        },
        "measurement": "whole probe including instruction fetch and final transaction drain; not decode TPOT",
    }
    if args.scope in {"layer0-ep8-fp32", "layer2-ep8-mixed", "decode40-mixed"}:
        manifest["actual_topology"].update(
            cards=8,
            dies=32,
            logical_cores=1088,
            instantiated_cores=run["cores"],
            routers=1280,
            sram_ports=run["cores"],
            outstanding_transactions=run["cores"] * 16,
            per_core_outstanding_limit=16,
            receive_credits_per_directed_link=16,
            card_wiring="bidirectional line",
            die_wiring="bidirectional line",
            local_routing="column6 comb spanning tree",
            hbm_ports_per_card=8,
            hbm_shared_bytes_s_per_card=10000000000000,
            hbm_first_response_ticks=13200,
            calendar="12 collective / 4 PGAS",
            su_tx_bytes_s_per_port=896000000000,
        )
        manifest["measurement"] = (
            args.scope
            + "; instruction fetch + dependency waits + drain; not decode TPOT"
        )
    write(args.output / "manifest.json", manifest)
    coverage(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "all",
            "build",
            "export",
            "simulate",
            "render",
            "verify",
            "audit",
            "benchmark",
            "capacity",
            "export-probe-internal",
        ],
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT / "configs/deepseek_v41_flash_1017_wse8.yaml",
    )
    parser.add_argument(
        "--deps-root", type=Path, default=WORKSPACE / ".wse-toolchains/wse8-decode"
    )
    parser.add_argument("--network-build", type=Path, default=REPO / "build-wse8")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument(
        "--origin-bundle",
        type=Path,
        help="Repartition a validated decode40 frontend bundle without rerunning the oracle",
    )
    parser.add_argument("--cmake")
    parser.add_argument(
        "--scope",
        choices=[
            "decode",
            "probe",
            "layer0-fp32",
            "layer0-ep8-fp32",
            "layer2-ep8-mixed",
            "decode40-mixed",
        ],
        default="decode",
    )
    parser.add_argument("--native-trace", action="store_true")
    parser.add_argument(
        "--packed-swa",
        action="store_true",
        help="FP8/E8M0 backing, device ring updates and dequantization",
    )
    parser.add_argument(
        "--quantized-moe",
        action="store_true",
        help="packed FP4 routed / FP8 shared MoE; other precision follows scope",
    )
    parser.add_argument("--trace-cores", default="0")
    parser.add_argument("--trace-window", default="0:5000")
    parser.add_argument("--backend", choices=["ssm-coupled", "event-cost"])
    parser.add_argument(
        "--fidelity", choices=["fast", "balanced", "reference"], default="fast"
    )
    parser.add_argument(
        "--value-mode", choices=["replay", "synthetic", "functional"], default="replay"
    )
    parser.add_argument("--decision-bundle", type=Path)
    parser.add_argument(
        "--router-memory-policy", choices=("single-write", "ssm-reference", "ssm-local")
    )
    parser.add_argument(
        "--trace-level", choices=["none", "summary", "detail"], default="summary"
    )
    parser.add_argument("--routing", choices=["uniform", "hotspot"], default="uniform")
    parser.add_argument("--workers", type=int, choices=[0, 1, 2, 4], default=4)
    parser.add_argument(
        "--scheduler", choices=["cycle", "event", "cost-event"], default="cycle"
    )
    parser.add_argument("--cores", type=int, choices=[1, 2, 8, 16], default=1)
    parser.add_argument("--tensor-parallel", type=int, choices=(1, 2), default=1)
    parser.add_argument(
        "--sram-placement",
        choices=("assigned-core", "card-pool"),
        default="assigned-core",
    )
    parser.add_argument("--simulator-binary", type=Path)
    parser.add_argument("--experts", type=int, choices=(16, 384), default=16)
    parser.add_argument("--seed", type=int, default=271)
    parser.add_argument("--latency-ticks", type=int, default=660)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--context-len", type=int, default=127)
    parser.add_argument("--decode-steps", type=int, default=3)
    args = parser.parse_args()
    if args.backend is None:
        args.backend = (
            "ssm-coupled"
            if args.scope != "decode"
            or args.stage in {"audit", "export-probe-internal"}
            else "event-cost"
        )
    if args.router_memory_policy and (
        args.backend != "event-cost" or args.stage not in {"all", "export"}
    ):
        parser.error(
            "--router-memory-policy applies when exporting an event-cost bundle"
        )
    if args.backend == "event-cost":
        sys.path.insert(0, str(PROJECT))
        from fast_runtime.driver import execute

        execute(args)
        return
    if args.sram_placement != "assigned-core" and args.scope != "decode40-mixed":
        parser.error("--sram-placement requires decode40-mixed")
    if args.experts != 16 and args.scope not in {"decode40-mixed", "layer2-ep8-mixed"}:
        parser.error("--experts requires layer2-ep8-mixed or decode40-mixed")
    if args.tensor_parallel != 1 and args.scope not in {
        "decode40-mixed",
        "layer2-ep8-mixed",
    }:
        parser.error("--tensor-parallel requires layer2-ep8-mixed or decode40-mixed")
    if args.simulator_binary is not None:
        args.simulator_binary = args.simulator_binary.resolve()
    for key in ["config", "deps_root", "network_build", "output", "bundle"]:
        if getattr(args, key) is not None:
            setattr(args, key, getattr(args, key).resolve())
    if (
        min(args.batch_size, args.decode_steps, args.latency_ticks) < 1
        or args.context_len < 0
    ):
        parser.error("positive B/steps/latency and nonnegative context required")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        if args.stage == "export-probe-internal":
            export_internal(args)
            return
        if args.stage in {"audit", "all"}:
            model_audit(args)
        if args.stage in {"build", "all"}:
            build(args)
        if args.stage in {"export", "all"}:
            export(args)
        if args.stage in {"simulate", "all"}:
            simulate(args)
        if args.stage in {"verify", "all", "render"}:
            from trace_report import verify, render

            verify(args.output)
            if args.scope == "decode40-mixed":
                env = os.environ.copy()
                env["PYTHONPATH"] = str(args.deps_root / "pypto/python")
                command(
                    args,
                    [
                        args.deps_root / "venv/bin/python",
                        PROJECT / "tests/reduced_decode_pipeline.py",
                        "--ssm",
                        args.deps_root / "ssm",
                        "--output",
                        args.output,
                        "--stage",
                        "verify",
                    ],
                    "verify-decode40",
                    env,
                )
            if args.scope in {"layer0-fp32", "layer0-ep8-fp32", "layer2-ep8-mixed"}:
                env = os.environ.copy()
                env["PYTHONPATH"] = str(args.deps_root / "pypto/python")
                command(
                    args,
                    [
                        args.deps_root / "venv/bin/python",
                        PROJECT / "tests/layer_pipeline.py",
                        "--ssm",
                        args.deps_root / "ssm",
                        "--output",
                        args.output,
                        "--bundle",
                        args.bundle or args.output / "bundle",
                        "--stage",
                        "verify",
                    ],
                    "verify-layer",
                    env,
                )
            if args.stage in {"all", "render"}:
                render(args.output)
            coverage(args)
    except Exception as error:
        write(
            args.output / "failure.json",
            {
                "stage": args.stage,
                "scope": args.scope,
                "error": str(error),
                "passed": False,
            },
        )
        print(str(error), file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
