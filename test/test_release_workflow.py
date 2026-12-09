import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = (ROOT / ".github" / "workflows" / "build_release.yml").read_text(
    encoding="utf-8"
)
PYTEST_CONFIG = (ROOT / "pytest.ini").read_text(encoding="utf-8")


def _job_block(name):
    match = re.search(
        rf"(?ms)^  {re.escape(name)}:\n(?P<body>.*?)(?=^  [a-zA-Z0-9_-]+:\n|\Z)",
        WORKFLOW,
    )
    assert match is not None, f"workflow job {name!r} is missing"
    return match.group("body")


def _job_needs(name):
    block = _job_block(name)
    match = re.search(r"(?m)^    needs: \[(?P<jobs>[^\]]+)\]$", block)
    assert match is not None, f"workflow job {name!r} must use an explicit needs list"
    return {job.strip() for job in match.group("jobs").split(",")}


def test_package_publication_waits_for_all_tests_and_artifacts():
    assert _job_needs("publish-packages") == {
        "resolve-release",
        "test",
        "rust-test",
        "build-wheels-linux",
        "build-wheels-linux-aarch64",
        "build-wheels",
        "build-sdist",
    }


def test_aarch64_wheels_run_on_a_native_arm_runner_for_every_supported_python():
    block = _job_block("build-wheels-linux-aarch64")
    assert "runs-on: ubuntu-24.04-arm" in block
    assert "manylinux: 2014" in block
    # Native arm64 container build: no cross target, so no QEMU/cross toolchain.
    assert "target: aarch64-unknown-linux-gnu" not in block
    for version in ("39", "310", "311", "312", "313"):
        assert f"/opt/python/cp{version}-cp{version}/bin/python" in block
    assert "uses: actions/setup-python@v5" in block
    assert "name: wheels-manylinux-aarch64" in block
    assert "dist/*.whl" in block
    # Wheels are built only after the same test jobs that gate the other wheels.
    assert _job_needs("build-wheels-linux-aarch64") == {
        "resolve-release",
        "test",
        "rust-test",
    }


def test_aarch64_wheels_are_elf_verified_and_smoke_tested():
    block = _job_block("build-wheels-linux-aarch64")

    verify = re.search(
        r"(?ms)^    - name: Verify aarch64 wheel archives\n"
        r"(?P<body>.*?)(?=^    - name: |\Z)",
        block,
    )
    assert verify is not None
    verify_body = verify.group("body")
    # One wheel per supported Python tag, tagged manylinux, AArch64 ELF only.
    assert 'f"-{candidate}-" in name' in verify_body
    assert "manylinux" in verify_body
    assert "0xB7" in verify_body
    assert "struct.unpack_from" in verify_body

    smoke = re.search(
        r"(?ms)^    - name: Smoke test the aarch64 wheel\n"
        r"(?P<body>.*?)(?=^    - name: |\Z)",
        block,
    )
    assert smoke is not None
    smoke_body = smoke.group("body")
    assert "pip install --no-deps" in smoke_body
    assert "from apexbase._core import ApexStorage" in smoke_body
    assert 'platform.machine() != "aarch64"' in smoke_body


def test_rust_test_matrix_pins_the_linux_image_that_ships_its_apt_dependency():
    # ubuntu-latest moved to 26.04, which no longer packages
    # protobuf-compiler; the Rust test job must use an image that still does.
    block = _job_block("rust-test")
    assert "os: [ubuntu-24.04, windows-latest, macos-latest]" in block
    assert "protobuf-compiler" in block


def test_release_workflow_runs_every_rust_test_even_for_manual_dispatch():
    block = _job_block("rust-test")
    assert "cargo test --no-default-features" in block
    assert "cargo check" not in block


def test_release_workflow_does_not_filter_or_silently_skip_python_tests():
    block = _job_block("test")
    configured_addopts = PYTEST_CONFIG.split("# Markers", 1)[0]
    for selector in ("--ignore", "--deselect"):
        assert selector not in block
        assert selector not in configured_addopts
    assert re.search(r"(?m)^\s+-[km]\s", block) is None
    assert re.search(r"(?m)^\s+-[km]\s", configured_addopts) is None
    for dependency in (
        "duckdb==1.1.3",
        "pylance==0.32.0",
        "sqliteai-vector==1.0.0",
        # bench_memory_engines.py samples RSS with psutil inside child
        # interpreters, so the test job must install it.
        "psutil==7.1.3",
    ):
        assert dependency in block
    assert '"apsw==3.50.1.0"' in block
    assert 'else "apsw==3.53.1.0"' in block
    assert "--junitxml=pytest-results.xml" in block
    assert 'findall(".//skipped")' in block


def test_cargo_and_pypi_publish_from_the_same_job_step():
    block = _job_block("publish-packages")
    publish_step = re.search(
        r"(?ms)^    - name: Publish missing packages together\n"
        r"(?P<body>.*?)(?=^    - name: |\Z)",
        block,
    )

    assert publish_step is not None
    assert "cargo publish --no-default-features" in publish_step.group("body")
    assert "python -m twine upload" in publish_step.group("body")


def test_github_release_requires_the_combined_publication_job():
    assert _job_needs("create-release") == {
        "resolve-release",
        "publish-packages",
        "publish-legacy",
    }
    block = _job_block("create-release")
    assert "needs.resolve-release.outputs.package_kind == 'maturin'" in block
    assert "needs.resolve-release.outputs.package_kind == 'legacy'" in block
    assert "needs.publish-packages.result == 'success'" in block
    assert "needs.publish-legacy.result == 'success'" in block
    assert "needs.publish.result" not in block
    assert "needs.publish-crate.result" not in block


def test_github_release_reads_notes_from_the_release_tag():
    block = _job_block("create-release")

    assert "ref: ${{ needs.resolve-release.outputs.tag_name }}" in block
    assert "github.event.repository.default_branch" not in block


def test_publication_confirms_both_registries():
    block = _job_block("publish-packages")

    assert "Confirm both registries contain the version" in block
    assert "https://crates.io/api/v1/crates/apexbase/${VERSION}" in block
    assert "https://pypi.org/pypi/apexbase/${VERSION}/json" in block
