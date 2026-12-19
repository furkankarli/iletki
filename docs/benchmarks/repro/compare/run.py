#!/usr/bin/env python3
"""Cross-library viewport comparison: datasets, GPU checks, alternating runs, validation, summary.

Usage (from the repository root, or through docs/benchmarks/repro/compare.sh):
  run.py --gpu "RTX 4050" [--libs iletki,vtk,occt] [--suite all|2d,3d,points]
         [--only scenario,...] [--profile quick|full] [--out DIR]

``--gpu`` is a case-insensitive substring of the renderer name. Every adapter reports the
renderer it actually used; a run on any other GPU is rejected, never silently reported.

Output directory: manifest.json, raw.csv, logs/, shots/, validation.json, montage.png, summary.md.
"""

import argparse
import datetime
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPRO = HERE.parent
ROOT = REPRO.parents[2]
sys.path.insert(0, str(HERE))
# Keep the checkout clean: no __pycache__ next to the scripts (children inherit the variable).
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import datasets

CSV_HEADER = "library,version,renderer,scenario,run,phase,frame,ms,extra\n"
SUITES = {
    "iletki": {"2d", "3d", "points"},
    "vtk": {"2d", "3d", "points"},
    "occt": {"3d"},
}
GL_NO_VSYNC = {"__GL_SYNC_TO_VBLANK": "0", "vblank_mode": "0"}


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, check=False, **kw)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def warm_page_cache(path):
    with open(path, "rb") as f:
        while f.read(1 << 24):
            pass


# ---------------------------------------------------------------------------------------------
# Library runners: each returns (env, argv-prefix) or raises Unavailable.
# ---------------------------------------------------------------------------------------------
class Unavailable(Exception):
    pass


class IletkiRunner:
    name = "iletki"

    def __init__(self, gpu, out):
        res = sh(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "-p",
                "iletki",
                "--features",
                "cad2d,cad3d,points,io",
                "--example",
                "compare_bench",
                "--message-format=json",
            ],
            cwd=ROOT,
        )
        exe = None
        for line in res.stdout.splitlines():
            if '"executable"' in line and "compare_bench" in line:
                exe = json.loads(line).get("executable") or exe
        if res.returncode != 0 or not exe:
            raise Unavailable(
                "cargo build of the compare_bench example failed:\n"
                + res.stderr[-2000:]
            )
        self.argv = [exe]
        self.env = {"COMPARE_GPU_MATCH": gpu}

    def command(self, job):
        return self.argv + [str(job)], self.env


class VtkRunner:
    """VTK on EGL: the device index is probed so the GPU choice does not depend on the display."""

    name = "vtk"
    PROBE = (
        "import vtk\nrw=vtk.vtkRenderWindow();rw.SetOffScreenRendering(1);rw.SetSize(16,16)\n"
        "rw.AddRenderer(vtk.vtkRenderer());rw.Render()\n"
        "print([l for l in rw.ReportCapabilities().splitlines() if 'renderer string' in l])\n"
    )

    def __init__(self, gpu, out):
        if sh([sys.executable, "-c", "import vtk"]).returncode != 0:
            raise Unavailable("python module `vtk` is not installed (pip install vtk)")
        self.adapter = REPRO / "competitors" / "vtk" / "adapter.py"
        candidates = [
            {
                "VTK_DEFAULT_OPENGL_WINDOW": "vtkEGLRenderWindow",
                "VTK_DEFAULT_EGL_DEVICE_INDEX": str(i),
            }
            for i in range(8)
        ]
        candidates.append({})  # platform default (GLX/WGL/Cocoa)
        for cand in candidates:
            env = {**os.environ, **cand, **GL_NO_VSYNC}
            res = sh([sys.executable, "-c", self.PROBE], env=env, timeout=120)
            if res.returncode == 0 and gpu.lower() in res.stdout.lower():
                self.env = {**cand, **GL_NO_VSYNC}
                return
        raise Unavailable(f"no VTK OpenGL context on a renderer matching `{gpu}`")

    def command(self, job):
        return [sys.executable, str(self.adapter), str(job)], self.env


class OcctRunner:
    """OCCT DRAW harness (GLX/WGL). Fedora ships no unversioned TK*.so names, which `pload`
    needs: a private symlink directory is created when they are missing."""

    name = "occt"
    GPU_ENVS = (
        {},
        {"__NV_PRIME_RENDER_OFFLOAD": "1", "__GLX_VENDOR_LIBRARY_NAME": "nvidia"},
        {"__GLX_VENDOR_LIBRARY_NAME": "mesa", "DRI_PRIME": "1"},
        {"__GLX_VENDOR_LIBRARY_NAME": "mesa", "DRI_PRIME": "0"},
    )

    def __init__(self, gpu, out):
        drawexe = shutil.which("DRAWEXE")
        if not drawexe:
            raise Unavailable("DRAWEXE (Open CASCADE DRAW harness) is not on PATH")
        self.adapter = REPRO / "competitors" / "occt" / "adapter.tcl"
        base = {**GL_NO_VSYNC}
        res_dir = self._resource_dir()
        if res_dir:
            base["CSF_DrawPluginDefaults"] = str(res_dir / "DrawResources")
            base["CSF_ShadersDirectory"] = str(res_dir / "Shaders")
        libdir = self._unversioned_libs(out)
        if libdir:
            base["LD_LIBRARY_PATH"] = (
                f"{libdir}:{os.environ.get('LD_LIBRARY_PATH', '')}"
            )
        probe = Path(out) / "occt-probe.tcl"
        probe.write_text(
            "pload VISUALIZATION\nvinit -name p -width 16 -height 16 -virtual 1\n"
            'puts "PROBE [vglinfo]"\nexit\n'
        )
        for cand in self.GPU_ENVS:
            env = {**os.environ, **base, **cand}
            res = sh([drawexe, "-b", "-f", str(probe)], env=env, timeout=120)
            text = res.stdout.encode("utf-8", "replace").decode("utf-8", "replace")
            m = re.search(r"GLdevice:\s*(.+)", text)
            if m and gpu.lower() in m.group(1).lower():
                self.env = {**base, **cand}
                self.argv = [drawexe, "-b", "-f"]
                return
        raise Unavailable(
            f"no OCCT OpenGL context on a renderer matching `{gpu}` "
            "(GLX follows the display server's GPU on hybrid laptops)"
        )

    @staticmethod
    def _resource_dir():
        for cand in (
            "/usr/share/opencascade/resources",
            "/usr/share/opencascade/resources/",
            os.environ.get("CASROOT", "") + "/resources",
        ):
            if cand and Path(cand, "DrawResources").is_dir():
                return Path(cand)
        return None

    @staticmethod
    def _unversioned_libs(out):
        libs = glob.glob("/usr/lib64/libTK*.so.*") + glob.glob(
            "/usr/lib/x86_64-linux-gnu/libTK*.so.*"
        )
        missing = [
            p
            for p in libs
            if re.search(r"\.so\.\d+\.\d+$", p)
            and not Path(re.sub(r"\.so\..*$", ".so", p)).exists()
        ]
        if not missing:
            return None
        d = Path(out) / "occt-lib"
        d.mkdir(parents=True, exist_ok=True)
        for p in missing:
            link = d / re.sub(r"\.so\..*$", ".so", Path(p).name)
            if not link.exists():
                link.symlink_to(p)
        return d

    def command(self, job):
        return self.argv + [str(self.adapter)], {**self.env, "COMPARE_JOB": str(job)}


RUNNERS = {"iletki": IletkiRunner, "vtk": VtkRunner, "occt": OcctRunner}


# ---------------------------------------------------------------------------------------------
def write_job(path, spec, prof, sc, index, run, out_csv, shot):
    r = spec["render"]
    lines = {
        "scenario": sc["id"],
        "suite": sc["suite"],
        "run": run,
        "dataset": Path(index["dataset"]).resolve(),
        "cameras": Path(index["cameras"]).resolve(),
        "width": r["width"],
        "height": r["height"],
        "msaa": r["msaa"],
        "warmup": prof["warmup"],
        "frames": prof["frames"],
        "throughput_frames": prof["throughput_frames"],
        "frames_in_flight": 2,
        "screenshot_frame": spec["screenshot_frame"],
        "background_rgba8": ",".join(str(c) for c in (*r["background_srgb8"], 255)),
        "out_csv": Path(out_csv).resolve(),
        "shot": Path(shot).resolve(),
    }
    for k, v in sc.get("style", {}).items():
        if isinstance(v, bool):
            v = "true" if v else "false"
        elif isinstance(v, list):
            v = ",".join(str(x) for x in v)
        lines[f"style.{k}"] = v
    path.write_text("".join(f"{k}={v}\n" for k, v in lines.items()))


def environment(gpu):
    def read(p):
        try:
            return Path(p).read_text().strip()
        except OSError:
            return "n/a"

    rev = sh(["git", "rev-parse", "HEAD"], cwd=ROOT).stdout.strip()
    dirty = bool(
        sh(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT
        ).stdout.strip()
    )
    cpu = "n/a"
    for line in read("/proc/cpuinfo").splitlines():
        if line.startswith("model name"):
            cpu = line.split(":", 1)[1].strip()
            break
    pkgs = (
        sh(
            ["rpm", "-q", "vulkan-loader", "mesa-vulkan-drivers", "mesa-dri-drivers"]
        ).stdout
        if shutil.which("rpm")
        else ""
    )
    nvidia = (
        sh(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
        ).stdout
        if shutil.which("nvidia-smi")
        else ""
    )
    return {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "revision": rev + ("-dirty" if dirty else ""),
        "rustc": sh(["rustc", "-V"]).stdout.strip(),
        "python": platform.python_version(),
        "os": platform.platform(),
        "cpu": cpu,
        "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "power_profile": sh(["powerprofilesctl", "get"]).stdout.strip()
        if shutil.which("powerprofilesctl")
        else "n/a",
        "packages": pkgs.strip().splitlines(),
        "nvidia": nvidia.strip(),
        "gpu_match": gpu,
    }


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--gpu", required=True, help="substring of the renderer name, e.g. 'RTX 4050'"
    )
    ap.add_argument("--libs", default="iletki,vtk,occt")
    ap.add_argument("--suite", default="all")
    ap.add_argument("--only", default="")
    ap.add_argument("--profile", default="full", choices=["full", "quick"])
    ap.add_argument(
        "--runs", type=int, default=0, help="override the profile's run count"
    )
    ap.add_argument("--datasets", default=str(ROOT / "out" / "compare" / "datasets"))
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--timeout", type=int, default=1800, help="seconds per adapter invocation"
    )
    args = ap.parse_args()

    spec = json.loads((HERE / "workloads.json").read_text())
    prof = dict(spec["profiles"][args.profile])
    if args.runs:
        prof["runs"] = args.runs
    suites = (
        {"2d", "3d", "points"} if args.suite == "all" else set(args.suite.split(","))
    )
    only = {s for s in args.only.split(",") if s}
    scenarios = [
        s
        for s in spec["scenarios"]
        if s["suite"] in suites and (not only or s["id"] in only)
    ]
    if not scenarios:
        sys.exit("no scenario selected")

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    gpu_tag = re.sub(r"[^a-z0-9]+", "-", args.gpu.lower()).strip("-")
    out = Path(args.out or ROOT / "out" / "compare" / f"{stamp}-{gpu_tag}")
    (out / "logs").mkdir(parents=True, exist_ok=True)
    (out / "shots").mkdir(exist_ok=True)
    jobs_dir = Path(tempfile.mkdtemp(prefix="compare-jobs-", dir=out))

    print(f"[compare] datasets -> {args.datasets}", flush=True)
    index = datasets.build(spec, Path(args.datasets), {s["id"] for s in scenarios})

    runners, skipped = {}, {}
    for lib in [l for l in args.libs.split(",") if l]:
        if lib not in RUNNERS:
            sys.exit(f"unknown library `{lib}` (known: {', '.join(RUNNERS)})")
        try:
            runners[lib] = RUNNERS[lib](args.gpu, out)
            print(f"[compare] {lib}: ready", flush=True)
        except (Unavailable, subprocess.TimeoutExpired) as exc:
            skipped[lib] = str(exc)
            print(f"[compare] {lib}: SKIPPED - {exc}", flush=True)

    manifest = {
        "environment": environment(args.gpu),
        "profile": args.profile,
        **prof,
        "workloads_sha256": sha256(HERE / "workloads.json"),
        "scenarios": [s["id"] for s in scenarios],
        "libraries": list(runners),
        "skipped_libraries": skipped,
        "renderers": {},
        "datasets": {},
        "failures": [],
    }
    for s in scenarios:
        d = index[s["id"]]["dataset"]
        manifest["datasets"][s["id"]] = {"file": Path(d).name, "sha256": sha256(d)}

    raw = out / "raw.csv"
    raw.write_text(CSV_HEADER)
    libs = list(runners)
    for run in range(1, prof["runs"] + 1):
        order = libs if run % 2 else list(reversed(libs))
        for sc in scenarios:
            for lib in order:
                if sc["suite"] not in SUITES[lib]:
                    continue
                tag = f"{lib}__{sc['id']}__run{run}"
                shot = out / "shots" / tag if run == 1 else jobs_dir / tag
                job = jobs_dir / f"{tag}.job"
                write_job(job, spec, prof, sc, index[sc["id"]], run, raw, shot)
                warm_page_cache(index[sc["id"]]["dataset"])
                argv, env = runners[lib].command(job)
                print(
                    f"[compare] run {run}/{prof['runs']} {sc['id']:<18} {lib}",
                    flush=True,
                )
                try:
                    res = sh(argv, env={**os.environ, **env}, timeout=args.timeout)
                    text, code = res.stdout + res.stderr, res.returncode
                except subprocess.TimeoutExpired:
                    text, code = "TIMEOUT", -1
                (out / "logs" / f"{tag}.log").write_text(text)
                m = re.search(r"RENDERER:\s*(.+)", text)
                renderer = m.group(1).strip() if m else ""
                if renderer:
                    manifest["renderers"][lib] = renderer
                if (
                    code != 0
                    or not renderer
                    or args.gpu.lower() not in renderer.lower()
                ):
                    reason = f"exit={code} renderer={renderer!r}"
                    manifest["failures"].append({"job": tag, "reason": reason})
                    print(
                        f"[compare]   FAILED {reason} (see logs/{tag}.log)", flush=True
                    )
    shutil.rmtree(jobs_dir, ignore_errors=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))

    bg = ",".join(str(c) for c in spec["render"]["background_srgb8"])
    sh(
        [
            sys.executable,
            str(HERE / "validate.py"),
            str(out / "shots"),
            "--background",
            bg,
            "--json",
            str(out / "validation.json"),
            "--montage",
            str(out / "montage.png"),
        ]
    )
    res = sh([sys.executable, str(HERE / "summarize.py"), str(out)])
    print(res.stdout, res.stderr, sep="", flush=True)
    print(f"[compare] done: {out}")


if __name__ == "__main__":
    main()
