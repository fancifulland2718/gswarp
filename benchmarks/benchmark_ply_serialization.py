"""Windows CPU-only benchmark for Graphdeco PLY serialization.

Examples:
  python benchmarks/benchmark_ply_serialization.py --model lego=/models/lego --model truck=/models/truck --output /results/ply --trainer /src/gaussian-splatting
  python benchmarks/benchmark_ply_serialization.py --path model=/data/final.ply --output /results/ply --orders ABBA
  python benchmarks/benchmark_ply_serialization.py --check-semantics --output /results/ply-semantics

Requires NumPy and plyfile. Model paths can name a PLY or a directory containing
point_cloud/iteration_*/point_cloud.ply. Each arm uses a fresh process and retains
its output for bytewise validation. Timed work excludes input loading, validation
and GPU transfers. No Torch, Forge or GPU API is imported. PlyData.write does not
include fsync; the operating-system file cache is not flushed. Physical process
RAM is sampled through Windows GetProcessMemoryInfo, not CUDA accounting.

"""
import argparse
import ast
import ctypes
import gc
import hashlib
import importlib.metadata
import io
import re
import warnings
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


class ProcessCounters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong)] + [
        (name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]


psapi = ctypes.WinDLL("psapi", use_last_error=True)
psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(ProcessCounters), ctypes.c_ulong]
psapi.GetProcessMemoryInfo.restype = ctypes.c_int
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.GetCurrentProcess.restype = ctypes.c_void_p
kernel32.OpenProcess.argtypes = [ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong]
kernel32.OpenProcess.restype = ctypes.c_void_p
kernel32.CloseHandle.argtypes = [ctypes.c_void_p]


def memory(handle=None):
    c = ProcessCounters()
    c.cb = ctypes.sizeof(c)
    ok = psapi.GetProcessMemoryInfo(handle or kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    if not ok:
        return {"error": ctypes.get_last_error()}
    return {"qpc": time.perf_counter(), "working_set": c.WorkingSetSize,
            "peak_working_set": c.PeakWorkingSetSize, "private_bytes": c.PrivateUsage}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def header(path):
    with Path(path).open("rb") as f:
        rows = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError("Missing end_header")
            rows.append(line)
            if line.strip() == b"end_header":
                return b"".join(rows)


def worker(args):
    pid_temp=args.result.with_suffix(".pid.tmp")
    pid_temp.write_text(str(os.getpid()),encoding="ascii")
    pid_temp.replace(args.result.with_suffix(".pid"))
    import numpy as np
    from plyfile import PlyData, PlyElement
    source = PlyData.read(args.input, mmap="r")
    data = source["vertex"].data
    names = list(data.dtype.names)
    dc = sorted((n for n in names if n.startswith("f_dc_")), key=lambda n: int(n.rsplit("_",1)[1]))
    rest = sorted((n for n in names if n.startswith("f_rest_")), key=lambda n: int(n.rsplit("_",1)[1]))
    groups = [["x","y","z"], dc, rest, ["opacity"], ["scale_0","scale_1","scale_2"],
              ["rot_0","rot_1","rot_2","rot_3"]]
    expected_names = groups[0] + ["nx","ny","nz"] + sum(groups[1:], [])
    assert names == expected_names and all(data.dtype[n] == np.dtype("float32") for n in names)
    assert all(np.count_nonzero(data[n]) == 0 for n in ("nx","ny","nz"))
    # Simulate the already-downloaded CPU arrays at save_ply's concatenate point.
    parts = [np.column_stack([data[n] for n in group]).astype(np.float32, copy=False) for group in groups]
    count = len(data)
    del data, source
    gc.collect()
    ready = memory()
    begin = time.perf_counter()
    xyz, f_dc, f_rest, opacities, scale, rotation = parts
    normals = np.zeros_like(xyz)
    dtype_full = [(n, "f4") for n in expected_names]
    if args.arm == "tuple":
        # Preserve order and allocations in the existing save_ply implementation.
        elements = np.empty(count, dtype=dtype_full)
        attributes = np.concatenate((xyz,normals,f_dc,f_rest,opacities,scale,rotation),axis=1)
        elements[:] = list(map(tuple, attributes))
    else:
        attributes = np.concatenate((xyz,normals,f_dc,f_rest,opacities,scale,rotation),axis=1)
        assert attributes.dtype == np.float32 and attributes.flags.c_contiguous
        elements = np.ascontiguousarray(attributes, dtype=np.float32).view(np.dtype(dtype_full)).reshape(-1)
        assert np.shares_memory(elements, attributes)
    el = PlyElement.describe(elements, "vertex")
    prepared = time.perf_counter()
    prepared_memory = memory()
    PlyData([el]).write(args.output)
    written = time.perf_counter()
    written_memory = memory()
    result = {"arm": args.arm, "points": count, "fields": expected_names,
              "prepare_s": prepared-begin, "write_s": written-prepared, "total_s": written-begin,
              "start_qpc": begin, "prepared_qpc": prepared, "written_qpc": written,
              "memory_ready": ready, "memory_prepared": prepared_memory, "memory_written": written_memory,
              "input_array_bytes": sum(a.nbytes for a in parts), "attribute_matrix_bytes": attributes.nbytes,
              "elements_share_attributes": bool(np.shares_memory(elements,attributes)),
              "output_bytes": args.output.stat().st_size,
              "python": sys.version, "numpy": np.__version__, "plyfile": importlib.metadata.version("plyfile")}
    del parts, xyz, normals, f_dc, f_rest, opacities, scale, rotation, attributes, elements, el
    gc.collect()
    # All validation is outside the timed region and its memory scope.
    original = PlyData.read(args.input,mmap="r")["vertex"].data
    saved = PlyData.read(args.output,mmap="r")["vertex"].data
    checks = {n: bool(np.array_equal(original[n].view(np.uint32),saved[n].view(np.uint32))) for n in expected_names}
    result["validation"] = {"header_exact": header(args.input)==header(args.output),
                            "file_sha256": digest(args.output), "input_sha256": args.input_hash,
                            "field_bits_exact": checks,
                            "normal_fields_zero": all(np.count_nonzero(saved[n])==0 for n in ("nx","ny","nz")),
                            "dtype_exact": original.dtype==saved.dtype,
                            "shape_exact": original.shape==saved.shape}
    v = result["validation"]
    v["all_passed"] = v["header_exact"] and v["file_sha256"]==args.input_hash and all(checks.values()) and v["normal_fields_zero"] and v["dtype_exact"] and v["shape_exact"]
    args.result.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    if not v["all_passed"]:
        raise SystemExit("PLY byte/field validation failed")


def run(args):
    inputs = {}
    for specification in args.models:
        label, separator, raw_path = specification.partition("=")
        if not separator:
            raw_path, label = label, Path(label).stem
        if not re.fullmatch(r"[A-Za-z0-9_-]+", label) or label in inputs:
            raise ValueError("Model labels must be unique letters, digits, underscores or hyphens")
        path = Path(raw_path).expanduser().resolve()
        if path.is_dir():
            candidates = list(path.glob("point_cloud/iteration_*/point_cloud.ply"))
            if not candidates:
                raise FileNotFoundError("No point_cloud/iteration_*/point_cloud.ply below " + str(path))
            path = max(candidates, key=lambda f: int(f.parent.name.removeprefix("iteration_")))
        if not path.is_file():
            raise FileNotFoundError(path)
        inputs[label] = path
    args.directory = args.output.resolve()
    args.directory.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(args.directory.parent).free
    expected_bytes = sum(len(order) for order in args.orders) * sum(f.stat().st_size for f in inputs.values())
    if free < expected_bytes + 2*1024**3:
        raise RuntimeError("Insufficient disk headroom for retained validation outputs")
    args.directory.mkdir(parents=True, exist_ok=False)
    def source_function(path, name):
        text=path.read_text(encoding="utf-8")
        node=next(n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.FunctionDef) and n.name==name)
        return {"file":str(path),"sha256":digest(path),"line":node.lineno,
                "source":"\n".join(text.splitlines()[node.lineno-1:node.end_lineno])+"\n"}
    source_functions = {}
    trainer = args.trainer / "scene/gaussian_model.py" if args.trainer else None
    if trainer:
        source_functions = {"save_ply":source_function(trainer,"save_ply"),
                            "scene_save":source_function(trainer.with_name("__init__.py"),"save"),
                            "get_exposure_from_name":source_function(trainer,"get_exposure_from_name")}
    report = {"scope": "CPU-only serialization from already-resident float32 parameter arrays, preserving current save_ply schema. Excludes GPU download and training.",
              "orders": args.orders, "labels": {"A":"tuple","B":"view"},
              "timing": "Each arm/block is a fresh process; prepare+PlyData.write only. No fsync; filesystem caching is not flushed.",
              "memory": "5ms parent samples use Windows GetProcessMemoryInfo; phase maxima exclude validation. PeakWorkingSet counters are process lifetime including loading, sampled at the end of timed work.",
              "disk_free_before": free, "expected_retained_ply_bytes": expected_bytes,
              "script_sha256": digest(__file__),
              "trainer_source_sha256": digest(trainer) if trainer else None,
              "source_functions": source_functions,
              "inputs": {k:{"path":str(v),"bytes":v.stat().st_size,"sha256":digest(v),"header":header(v).decode("ascii")} for k,v in inputs.items()},
              "runs":[]}
    report_path = args.directory/"report.json"
    for scene,path in inputs.items():
        for order in report["orders"]:
            for index,label in enumerate(order):
                arm = report["labels"][label]
                tag = f"{scene}-{order}-{index}-{arm}"
                output,result,log = (args.directory/(tag+suffix) for suffix in (".ply",".json",".log"))
                cmd = [sys.executable,str(Path(__file__).resolve()),"--worker","--arm",arm,"--input",str(path),
                       "--input-hash",report["inputs"][scene]["sha256"],"--output",str(output),"--result",str(result)]
                samples=[]
                worker_handle=None
                worker_pid=None
                with log.open("w",encoding="utf-8") as stream:
                    process=subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT)
                    while process.poll() is None:
                        # Windows venv python.exe is a redirector: its own handle
                        # can refer to a 4 MiB launcher, not the actual worker.
                        if worker_handle is None and result.with_suffix(".pid").is_file():
                            worker_pid=int(result.with_suffix(".pid").read_text())
                            worker_handle=kernel32.OpenProcess(0x410,False,worker_pid)
                            if not worker_handle:
                                raise ctypes.WinError(ctypes.get_last_error())
                        if worker_handle is not None:
                            samples.append(memory(worker_handle))
                        time.sleep(.005)
                    rc=process.wait()
                    if worker_handle is not None:
                        kernel32.CloseHandle(worker_handle)
                row=json.loads(result.read_text()) if result.is_file() else {}
                phase_samples=[s for s in samples if "working_set" in s and row.get("start_qpc",float("inf"))<=s["qpc"]<=row.get("written_qpc",0)]
                row.update(tag=tag,scene=scene,order=order,block=index,returncode=rc,worker_pid=worker_pid,launcher_pid=process.pid,
                           sampled_phase_peak_working_set=max((s["working_set"] for s in phase_samples),default=None),
                           parent_samples=samples, artifacts={"output":str(output),"result":str(result),"log":str(log)})
                report["runs"].append(row)
                report_path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
                print(tag,"rc",rc,"prepare",row.get("prepare_s"),"write",row.get("write_s"),"peak",row.get("sampled_phase_peak_working_set"),flush=True)
                if rc != 0:
                    raise SystemExit(f"Worker failed: {tag}; inspect {log}")
    report["all_passed"] = all(r["validation"]["all_passed"] for r in report["runs"])
    report["completed"] = True
    report["disk_free_after"] = shutil.disk_usage(args.directory).free
    report_path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")


def fields(degree):
    return ['x','y','z','nx','ny','nz']+[f'f_dc_{i}' for i in range(3)]+[
        f'f_rest_{i}' for i in range(3*((degree+1)**2-1))]+['opacity']+[
        f'scale_{i}' for i in range(3)]+[f'rot_{i}' for i in range(4)]


def encode(elements):
    from plyfile import PlyData, PlyElement
    out=io.BytesIO()
    PlyData([PlyElement.describe(elements,'vertex')]).write(out)
    return out.getvalue()


def check_semantics(args):
    import numpy as np
    from plyfile import PlyData, PlyElement
    cases=[]
    # Include signed zero, infinities, quiet NaN payloads and signaling NaNs.
    patterns={
        'float32':np.array([0,0x80000000,0x3f800000,0xbf800000,0x7f800000,0xff800000,0x7fc00001,0x7fc01234,0x7f800001],dtype=np.uint32).view(np.float32),
        'float64':np.array([0,0x8000000000000000,0x3ff0000000000000,0xbff0000000000000,0x7ff0000000000000,0xfff0000000000000,0x7ff8000000000001,0x7ff8123400000000,0x7ff0000000000001],dtype=np.uint64).view(np.float64)}
    for degree in (0,3):
        names=fields(degree)
        target=np.dtype([(n,'f4') for n in names])
        for count in (0,17):
            for dtype, pattern in patterns.items():
                seed=np.resize(pattern,(count,len(names)))
                seed[:,3:6]=0
                for layout in ('C','Fortran','strided'):
                    if layout=='C': attributes=np.array(seed,order='C')
                    elif layout=='Fortran': attributes=np.array(seed,order='F')
                    else:
                        storage=np.empty((count,len(names)*2),dtype=dtype)
                        storage[:,::2]=seed
                        attributes=storage[:,::2]
                    with warnings.catch_warnings(record=True) as recorded:
                        warnings.simplefilter('always')
                        old=np.empty(count,dtype=target)
                        old[:]=list(map(tuple,attributes))
                        matrix=np.ascontiguousarray(attributes,dtype=np.float32)
                        new=matrix.view(target).reshape(-1)
                    a,b=encode(old),encode(new)
                    field_equal={n:np.array_equal(old[n].view(np.uint32),new[n].view(np.uint32)) for n in names}
                    cases.append(dict(points=count,degree=degree,columns=len(names),dtype=dtype,layout=layout,
                                      c_contiguous=attributes.flags.c_contiguous,field_bits_exact=field_equal,
                                      payload_exact=old.tobytes()==new.tobytes(),file_bytes_exact=a==b,
                                      normal_zero=all(np.count_nonzero(new[n])==0 for n in ('nx','ny','nz')),
                                      old_sha256=hashlib.sha256(a).hexdigest(),new_sha256=hashlib.sha256(b).hexdigest(),
                                      warnings=[str(w.message) for w in recorded]))
    result=dict(scope='Small CPU semantics, not a performance measurement. Legacy structured assignment versus ascontiguousarray(float32).view(structured).reshape(-1).',
                candidate='np.ascontiguousarray(attributes, dtype=np.float32).view(np.dtype(dtype_full)).reshape(-1)',
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                cases=cases,all_passed=all(c['file_bytes_exact'] and c['payload_exact'] and all(c['field_bits_exact'].values()) and c['normal_zero'] for c in cases))
    args.output.mkdir(parents=True,exist_ok=True)
    output=args.output/'semantics.json'
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(cases=len(cases),all_passed=result['all_passed'],failures=[{k:v for k,v in c.items() if k not in ('warnings','field_bits_exact')} for c in cases if not c['file_bytes_exact']]),indent=2))



    if not result["all_passed"]:
        raise SystemExit("Structured conversion semantics failed")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", "--path", action="append", dest="models", metavar="NAME=MODEL_OR_PLY",
                        help="Repeat for each model directory or PLY file; latest numbered model iteration is selected")
    parser.add_argument("--output",type=Path,required=True,help="New diagnostic output directory")
    parser.add_argument("--trainer",type=Path,help="Optional Graphdeco trainer root for source identity capture")
    parser.add_argument("--orders",nargs="+",choices=("ABBA","BAAB"),default=["ABBA","BAAB"])
    parser.add_argument("--check-semantics",action="store_true",help="Only run 24 small CPU byte-exact conversion checks")
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--arm",choices=("tuple","view"),help=argparse.SUPPRESS)
    parser.add_argument("--input",type=Path,help=argparse.SUPPRESS)
    parser.add_argument("--input-hash",help=argparse.SUPPRESS)
    parser.add_argument("--result",type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:
        worker(args)
    elif args.check_semantics:
        check_semantics(args)
    elif args.models:
        run(args)
    else:
        parser.error("Provide --model NAME=PATH, or --check-semantics")
