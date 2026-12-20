#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-only
"""Short, non-tuning Pascal audit. Run: python3 audit.py NEW_RESULT_DIR [--gl] [--reverse]."""
import argparse
from array import array
import csv
import ctypes as c
import json
import operator
import random
import statistics
import struct
import subprocess
import tempfile
import time
from pathlib import Path

SIZE = 64 * 1024**2
THREADS = 256
MATH_THREADS = 65536
OPS = 1024  # per accumulator
LANES = 8   # independent accumulators per thread
U, P, D = c.c_uint, c.c_void_p, c.c_uint64
ref = c.byref


def call(lib, name, *args):
    status = getattr(lib, name)(*args)
    if status:
        msg = c.c_char_p()
        if lib._name == 'libcuda.so.1' and lib.cuGetErrorString(status, ref(msg)) == 0:
            raise RuntimeError(f'{name}: {msg.value.decode()}')
        raise RuntimeError(f'{name}: {status}')


class Monitor:
    def __init__(self):
        self.lib = c.CDLL('libnvidia-ml.so.1')
        call(self.lib, 'nvmlInit_v2')
        count = U()
        call(self.lib, 'nvmlDeviceGetCount_v2', ref(count))
        if count.value != 1:
            raise RuntimeError('This single-GPU test requires exactly one NVIDIA GPU')
        self.handle = P()
        call(self.lib, 'nvmlDeviceGetHandleByIndex_v2', 0, ref(self.handle))

    def get(self, name, *args, kind=U):
        value = kind()
        call(self.lib, 'nvmlDeviceGet' + name, self.handle, *args, ref(value))
        return value.value

    def sample(self):
        temp = self.get('Temperature', 0)
        if temp >= 80:
            raise RuntimeError(f'Stopped at {temp} C')
        return dict(pstate='P' + str(self.get('PerformanceState')),
                    mem_MHz=self.get('ClockInfo', 2), sm_MHz=self.get('ClockInfo', 1),
                    temp_C=temp, power_W=self.get('PowerUsage') / 1000,
                    reasons=hex(self.get('CurrentClocksThrottleReasons', kind=D)))


HEADER = '.version 6.4\n.target sm_61\n.address_size 64\n'
INDEX = """
.reg .b32 i, block;
.reg .b64 out, off;
ld.param.u64 out, [output];
mov.u32 block, %ctaid.x;
mov.u32 i, %tid.x;
mad.lo.u32 i, block, 256, i;
"""
COPY = """
.visible .entry copy(.param .u64 output, .param .u64 input) {
""" + INDEX + """
.reg .b32 a,b,c,d;
.reg .b64 src;
ld.param.u64 src, [input];
mul.wide.u32 off, i, 16;
add.u64 src, src, off;
add.u64 out, out, off;
ld.global.v4.u32 {a,b,c,d}, [src];
st.global.v4.u32 [out], {a,b,c,d};
ret;
}
"""
# name: instruction, register type, Python struct format, packed operand, ops/instruction
MATH = {
    'fp32': ('fma.rn.f32', 'f32', 'f', 1., 2),
    'fp64': ('fma.rn.f64', 'f64', 'd', 1., 2),
    'fp16x2': ('fma.rn.f16x2', 'b32', 'I', 0x3c003c00, 4),
    'dp4a': ('dp4a.s32.s32', 'b32', 'I', 0x01010101, 8),
}


def packed(name, n):
    if name == 'fp16x2':
        return struct.unpack('<I', struct.pack('<ee', n, n))[0]
    return n


def math_ptx(name):
    inst, reg, fmt, _, _ = MATH[name]
    width = struct.calcsize(fmt)
    bits = f'b{width * 8}'
    lines = [f'.visible .entry {name}(.param .u64 output, .param .{bits} operand) {{',
             INDEX, '.reg .pred p;', f'.reg .{reg} x, a<{LANES}>;',
             f'ld.param.{bits} x, [operand];',
             f'mul.wide.u32 off, i, {width};', 'add.u64 out, out, off;']
    for j in range(LANES):
        init = struct.pack('<' + fmt, packed(name, j))
        lines.append(f'mov.{bits} a{j}, {int.from_bytes(init, "little")};')
    lines += [f'mov.u32 i, {OPS // 8};', 'again:']
    for _ in range(8):
        for j in range(LANES):
            lines.append(f'{inst} a{j}, x, x, a{j};')
    lines += ['sub.u32 i, i, 1;', 'setp.ne.u32 p, i, 0;', '@p bra again;']
    for j in range(LANES):
        lines.append(f'st.global.{bits} [out+{j * width * MATH_THREADS}], a{j};')
    return '\n'.join(lines + ['ret;', '}\n'])


# One warp per row. Both paths use 128-bit loads and four accumulators.
N = 4096


def matvec_ptx(name):
    integer = name == 'mv_int8'
    op = 'dp4a.s32.s32' if integer else 'fma.rn.f32'
    add = 'add.s32' if integer else 'add.f32'
    row_bytes = N if integer else N * 4
    lines = [f"""
.visible .entry {name}(.param .u64 output, .param .u64 input) {{
{INDEX}
.reg .b32 row, lane, k, a<4>, b<4>, acc<4>, tmp;
.reg .b64 mat, vec;
.reg .pred p;
shr.u32 row, i, 5;
and.b32 lane, i, 31;
mul.wide.u32 off, row, 4;
add.u64 out, out, off;
ld.param.u64 mat, [input];
add.u64 vec, mat, {row_bytes * N};
mul.wide.u32 off, row, {row_bytes};
add.u64 mat, mat, off;
mul.wide.u32 off, lane, 16;
add.u64 mat, mat, off;
add.u64 vec, vec, off;
mov.u32 k, {row_bytes // 512};
mov.b32 acc0, 0;
mov.b32 acc1, 0;
mov.b32 acc2, 0;
mov.b32 acc3, 0;
loop:
ld.global.v4.b32 {{a0,a1,a2,a3}}, [mat];
ld.global.v4.b32 {{b0,b1,b2,b3}}, [vec];"""]
    for j in range(4):
        lines.append(f'{op} acc{j}, a{j}, b{j}, acc{j};')
    lines += ['add.u64 mat, mat, 512;', 'add.u64 vec, vec, 512;',
              'sub.u32 k, k, 1;', 'setp.ne.u32 p, k, 0;', '@p bra loop;',
              f'{add} acc0, acc0, acc1;', f'{add} acc2, acc2, acc3;',
              f'{add} acc0, acc0, acc2;']
    for delta in (16, 8, 4, 2, 1):
        lines += [f'shfl.sync.bfly.b32 tmp, acc0, {delta}, 31, 0xffffffff;',
                  f'{add} acc0, acc0, tmp;']
    lines += ['setp.eq.u32 p, lane, 0;', '@p st.global.b32 [out], acc0;', 'ret;', '}\n']
    return '\n'.join(lines)


def matvec_data():
    # Small signed integers are exactly representable throughout both reductions.
    table = bytes((i % 15 - 7) & 255 for i in range(256))
    raw = random.Random(104).randbytes(N * N + N).translate(table)
    values = memoryview(raw).cast('b')
    vector = values[-N:]
    reference = [sum(map(operator.mul, values[i:i + N], vector)) for i in range(0, N * N, N)]
    return {'mv_fp32': (array('f', values).tobytes(), array('f', reference).tobytes()),
            'mv_int8': (raw, array('i', reference).tobytes())}


class Cuda:
    def __init__(self, bus):
        self.lib = c.CDLL('libcuda.so.1')
        self.run('cuInit', 0)
        self.device = c.c_int()
        self.run('cuDeviceGetByPCIBusId', ref(self.device), bus.encode())
        self.ctx = P()
        self.run('cuDevicePrimaryCtxRetain', ref(self.ctx), self.device)
        self.run('cuCtxSetCurrent', self.ctx)

    def run(self, name, *args):
        call(self.lib, name, *args)

    def prepare(self, data, mv):
        self.mv = mv
        self.module, self.src, self.dst = P(), D(), D()
        ptx = HEADER + COPY + ''.join(map(math_ptx, MATH))
        ptx += ''.join(map(matvec_ptx, self.mv))
        log = c.create_string_buffer(4096)
        opts = (c.c_int * 2)(5, 6)  # CU_JIT_ERROR_LOG_BUFFER, ..._SIZE_BYTES
        values = (P * 2)(c.addressof(log), len(log))
        try:
            self.run('cuModuleLoadDataEx', ref(self.module), ptx.encode(), 2, opts, values)
        except RuntimeError as err:
            raise RuntimeError(log.value.decode()) from err
        self.run('cuMemAlloc_v2', ref(self.src), c.c_size_t(max(SIZE, (N * N + N) * 4)))
        self.run('cuMemAlloc_v2', ref(self.dst), c.c_size_t(SIZE))
        self.run('cuMemcpyHtoD_v2', self.src, data, c.c_size_t(SIZE))
        self.start, self.end = P(), P()
        for event in (self.start, self.end):
            self.run('cuEventCreate', ref(event), 0)

    def kernel(self, name):
        fn = P()
        self.run('cuModuleGetFunction', ref(fn), self.module, name.encode())
        if name == 'copy':
            threads, operand, work = SIZE // 16, self.src, SIZE * 2
        elif name in self.mv:
            raw = self.mv[name][0]
            self.run('cuMemcpyHtoD_v2', self.src, raw, c.c_size_t(len(raw)))
            threads, operand, work = N * 32, self.src, 2 * N * N
        else:
            _, _, fmt, value, factor = MATH[name]
            operand = c.create_string_buffer(struct.pack('<' + fmt, value))
            threads, work = MATH_THREADS, MATH_THREADS * OPS * LANES * factor
        # Keep the argument storage alive as long as the launch parameters.
        args = (P * 2)(c.cast(c.pointer(self.dst), P), c.cast(c.pointer(operand), P))
        self.run('cuMemsetD8_v2', self.dst, 0, c.c_size_t(SIZE))

        def batch(repeats):
            self.run('cuEventRecord', self.start, None)
            for _ in range(repeats):
                self.run('cuLaunchKernel', fn, threads // THREADS, 1, 1,
                         THREADS, 1, 1, 0, None, args, None)
            self.run('cuEventRecord', self.end, None)
            self.run('cuEventSynchronize', self.end)
            elapsed = c.c_float()
            self.run('cuEventElapsedTime', ref(elapsed), self.start, self.end)
            return elapsed.value
        return batch, work

    def check(self, name, data):
        if name == 'copy':
            expected = data
        elif name in self.mv:
            expected = self.mv[name][1]
        else:
            fmt = MATH[name][2]
            step = 4 if name == 'dp4a' else 1
            expected = b''.join(struct.pack('<' + fmt, packed(name, j + OPS * step))
                                * MATH_THREADS for j in range(LANES))
        output = c.create_string_buffer(len(expected))
        self.run('cuMemcpyDtoH_v2', output, self.dst, c.c_size_t(len(expected)))
        if output.raw != expected:
            pos = next(i for i, (a, b) in enumerate(zip(output.raw, expected)) if a != b)
            raise RuntimeError(f'{name} verification failed at byte {pos}: '
                               f'{output.raw[pos:pos+8].hex()} vs {expected[pos:pos+8].hex()}')

    def close(self):
        for event in (self.start, self.end):
            self.run('cuEventDestroy_v2', event)
        for ptr in (self.src, self.dst):
            self.run('cuMemFree_v2', ptr)
        self.run('cuModuleUnload', self.module)
        self.run('cuCtxSetCurrent', None)
        self.run('cuDevicePrimaryCtxRelease_v2', self.device)


def load_gl(tmp):
    so = Path(tmp) / 'gl_copy.so'
    subprocess.run(['cc', '-O2', '-shared', '-fPIC', Path(__file__).with_name('gl_copy.c'),
                    '-o', so, '-lGL', '-lEGL'], check=True)
    lib = c.CDLL(str(so))
    lib.gl_setup.restype = c.c_char_p
    lib.gl_batch.restype = c.c_double
    lib.gl_close.restype = None
    return lib


def audit(folder, gl, reverse):
    fields = ('name,driver_version,pci.bus_id,compute_cap,memory.total,memory.free,'
              'power.limit,pcie.link.gen.current,pcie.link.width.current')
    info = subprocess.check_output(['nvidia-smi', '--query-gpu=' + fields,
                                    '--format=csv,noheader,nounits'], text=True)
    monitor = Monitor()
    gpu = dict(zip(fields.split(','), next(csv.reader([info.strip()], skipinitialspace=True)), strict=True))
    if gpu['compute_cap'] != '6.1' or float(gpu['memory.free']) < 768:
        raise RuntimeError('Expected sm_61 and at least 768 MiB free')
    mv = matvec_data()
    result = dict(gpu=gpu, reverse=reverse, stats=['min', 'median', 'max'],
                  matrix_size=N, copy_bytes=SIZE, start=time.strftime('%Y-%m-%dT%H:%M:%S%z'), phases={})
    data = random.Random(61).randbytes(SIZE)
    start = time.monotonic()
    with (folder / 'samples.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['elapsed_s', 'phase', 'warmup', 'repeats',
                                'gpu_ms', 'rate', 'unit', *monitor.sample()])
        writer.writeheader()

        def phase(name, batch=None, work=0, unit='', duration=1.2):
            rows = []
            begin = time.monotonic()
            repeats = 1
            while time.monotonic() - begin < duration:
                warm = time.monotonic() - begin < 0.30
                if batch:
                    ms = batch(repeats)
                    if ms <= 0:
                        raise RuntimeError(f'{name} timer failure')
                    rate = work * repeats / (ms * 1e6)
                else:
                    time.sleep(.025)
                    ms = rate = 0
                row = dict(elapsed_s=round(time.monotonic() - start, 5), phase=name,
                           warmup=int(warm), repeats=repeats, gpu_ms=ms, rate=rate,
                           unit=unit, **monitor.sample())
                writer.writerow(row)
                if not warm:
                    rows.append(row)
                if batch:
                    repeats = min(128, max(1, round(20 * repeats / ms)))
            stream.flush()
            if len(rows) < 3:
                raise RuntimeError('Too few steady samples')
            r = {'n': len(rows), 'unit': unit}
            for field in ('pstate', 'mem_MHz', 'reasons'):
                r[field] = sorted({row[field] for row in rows})
            for field in ('rate', 'sm_MHz', 'temp_C', 'power_W'):
                values = [row[field] for row in rows]
                r[field] = [round(x, 3) for x in (min(values), statistics.median(values), max(values))]
            result['phases'][name] = r
            print(name, r['pstate'], r['mem_MHz'], r['rate'][1], unit,
                  r['temp_C'][2], 'C', r['reasons'], flush=True)

        def graphics(name):
            if gl:
                if not gl.gl_clear_output():
                    raise RuntimeError('GL clear failed')
                phase(name, gl.gl_batch, SIZE * 2, 'GB/s', 1.6)
                if not gl.gl_check(data):
                    raise RuntimeError('GL verification failed')

        phase('desktop')
        if gl:
            renderer = gl.gl_setup(SIZE, data)
            if not renderer or gpu['name'] not in renderer.decode():
                raise RuntimeError(f'Unexpected EGL renderer {renderer!r}')
            result['renderer'] = renderer.decode()
        graphics('gl_before')
        cuda = Cuda(gpu['pci.bus_id'][-12:])
        phase('context_only')
        cuda.prepare(data, mv)
        phase('cuda_copy', *cuda.kernel('copy'), 'GB/s', 1.8)
        cuda.check('copy', data)
        graphics('gl_with_context')
        for name in MATH:
            phase(name, *cuda.kernel(name), 'GOP/s' if name == 'dp4a' else 'GFLOP/s')
            cuda.check(name, data)
        for name in (reversed(cuda.mv) if reverse else cuda.mv):
            phase(name, *cuda.kernel(name), 'GOP/s', 1.5)
            cuda.check(name, data)
        cuda.close()
        phase('released')
        graphics('gl_after')
        if gl:
            gl.gl_close()
        phase('desktop_after')
    call(monitor.lib, 'nvmlShutdown')
    result['verified'] = True
    (folder / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='New directory for CSV and JSON')
    parser.add_argument('--gl', action='store_true', help='Add OpenGL controls (cc, EGL, GL 4.3)')
    parser.add_argument('--reverse', action='store_true', help='Run INT8 matvec before FP32')
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        audit(args.folder, load_gl(tmp) if args.gl else None, args.reverse)
