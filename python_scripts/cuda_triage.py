#!/usr/bin/env python3
"""CUDA triage (temporary tool of doc/cuda_plan.md): for every folder with ktest.json run kslicer -shaderCC cuda
(the 'cuda' variant if there is one, else the first kmake) and compile the generated .cu with nvcc -c.
Usage: python3 python_scripts/cuda_triage.py <out dir> [prefix1,prefix2,...]; results in <out dir>/results.json and logs."""
import os, sys, json, glob, time, re, subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KSL  = ROOT + '/cmake-build-release/kslicer'
OUT  = sys.argv[1]
ONLY = sys.argv[2].split(',') if len(sys.argv) > 2 else None
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, ROOT + '/python_scripts')
from ktest.jsonc import loads as jsonc_loads  # noqa

def first_kmake(folder):
  try:
    kt = jsonc_loads(open(folder + '/ktest.json').read())
    for v in kt.get('variants', []):
      if v.get('backend') == 'cuda':
        return v.get('kmake', 'kmake.json'), v.get('options', {}), True
    v = kt['variants'][0]
    return v.get('kmake', 'kmake.json'), {}, False
  except Exception as e:
    return 'kmake.json', {}, False

def run(folder):
  name = os.path.relpath(folder, ROOT + '/apps').replace('/', '_')
  kmake, opts, has_cuda = first_kmake(folder)
  log_path = f'{OUT}/{name}.log'
  res = {'name': name, 'folder': folder, 'kmake': kmake, 'has_cuda_variant': has_cuda}
  with open(log_path, 'w') as log:
    t0 = time.time()
    cmd = [KSL, '-selfdir', ROOT, '-config', folder + '/' + kmake, '-shaderCC', 'cuda']
    for k, v in opts.items():
      cmd += [k, str(v)]
    log.write('$ ' + ' '.join(cmd) + '\n')
    log.flush()
    try:
      p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', timeout=600)
      out = p.stdout
      rc  = p.returncode
    except subprocess.TimeoutExpired:
      out, rc = 'TIMEOUT', -1
    log.write(out)
    errs = [l for l in out.splitlines() if 'error:' in l]
    gen_ok = rc == 0 and not errs and 'Finished!' in out
    res['gen'] = 'OK' if gen_ok else 'FAIL'
    res['gen_msg'] = (errs[0] if errs else ('rc=%d' % rc)) if not gen_ok else ''
    if not gen_ok:
      # crash message?
      if not errs:
        tail = [l for l in out.splitlines() if l.strip()][-3:]
        res['gen_msg'] += ' | ' + ' / '.join(tail)
      res['nvcc'] = '--'
      return res
    cus = [f for f in glob.glob(folder + '/**/*.cu', recursive=True) if os.path.getmtime(f) >= t0 - 1 and '/build/' not in f]
    if not cus:
      res['nvcc'] = 'NOCU'
      return res
    cu = max(cus, key=os.path.getmtime)
    res['cu'] = os.path.relpath(cu, ROOT)
    inc = [os.path.dirname(cu), folder, ROOT + '/apps/LiteMath', ROOT + '/apps/LiteMath/external', ROOT + '/apps', ROOT + '/apps/utils',
           ROOT + '/apps/RayTracing', ROOT + '/apps/LiteScene', ROOT + '/apps/vkutils', folder + '/include']
    ncmd = ['nvcc', '-std=c++17', '-arch=sm_89', '-c', cu, '-o', f'{OUT}/{name}.o', '-DCUDA_MATH', '-DUSE_CUDA',
            '-DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING', '-Xcompiler', '-fopenmp', '--expt-relaxed-constexpr'] + sum([['-I', i] for i in inc], [])
    log.write('\n$ ' + ' '.join(ncmd) + '\n')
    try:
      p = subprocess.run(ncmd, cwd=os.path.dirname(cu), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace', timeout=900)
      nout, nrc = p.stdout, p.returncode
    except subprocess.TimeoutExpired:
      nout, nrc = 'TIMEOUT', -1
    log.write(nout)
    nerrs = [l for l in nout.splitlines() if 'error' in l and 'warning' not in l]
    res['nvcc'] = 'OK' if nrc == 0 else 'FAIL'
    res['nvcc_errors'] = nerrs[:6]
    res['nvcc_nerr'] = len(nerrs)
  return res

folders = sorted(set(os.path.dirname(p) for p in glob.glob(ROOT + '/apps/tests/*/ktest.json') + glob.glob(ROOT + '/apps/*/ktest.json')))
if ONLY:
  folders = [f for f in folders if any(os.path.basename(f).startswith(o) for o in ONLY)]
with ThreadPoolExecutor(12) as ex:
  results = list(ex.map(run, folders))
json.dump(results, open(OUT + '/results.json', 'w'), indent=1)
for r in results:
  print(f"{r['gen']:4} {r['nvcc']:4} {r['name']:45} {r.get('gen_msg','')[:150]} {(r.get('nvcc_errors') or [''])[0][:200]}")
