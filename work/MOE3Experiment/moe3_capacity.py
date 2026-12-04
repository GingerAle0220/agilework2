"""Train dense RGB networks and compile generated full sensor sketches; never upload automatically."""
from pathlib import Path
import argparse, csv, hashlib, json, re, shutil, subprocess, sys, time
from datetime import datetime
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CLI = '/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli'
DEFAULT_TEMPLATE = ROOT.parent.parent / '2周目/ajairu1_neural-bottan3/ajairu1_neural-bottan3.ino'
PAIRS = [('result/キャリブレーションのみ/3.3-1.ppm','img/reference_image1_cmyk_large.png'),
         ('result/キャリブレーションのみ/6.4-1.ppm','img/reference_image2_cmyk_large.png')]

def load_data():
    xs, ys, sources = [], [], []
    for measured, target in PAIRS:
        p, q = ROOT/measured, ROOT/target
        x = np.asarray(Image.open(p).convert('RGB'))
        y = np.asarray(Image.open(q).convert('RGB'))
        h,w = x.shape[:2]
        y = y[(np.arange(h)*y.shape[0]//h)[:,None], (np.arange(w)*y.shape[1]//w)[None,:]]
        xs.append(x.reshape(-1,3)); ys.append(y.reshape(-1,3))
        sources.extend({'path':str(f),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in (p,q))
    return np.concatenate(xs).astype('float32')/255, np.concatenate(ys).astype('float32')/255, sources

def train(d, x, y, epochs, seed):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(3,d),nn.ReLU(),nn.Linear(d,d),nn.ReLU(),nn.Linear(d,3))
    xt,yt = torch.from_numpy(x),torch.from_numpy(y)
    optimizer = torch.optim.Adam(model.parameters(),lr=0.01)
    for epoch in range(epochs):
        optimizer.zero_grad()
        mse = ((model(xt)-yt)**2).mean()
        loss = mse + 1e-6*sum(p.abs().sum() for n,p in model.named_parameters() if 'weight' in n)
        if not torch.isfinite(loss): raise ValueError('Non-finite training loss')
        loss.backward(); optimizer.step()
        if (epoch+1)%5000==0: print(f'd={d} epoch={epoch+1} MSE={mse.item():.8f}',flush=True)
    model.eval()
    with torch.no_grad():
        prediction = model(xt)
        raw = ((prediction-yt)**2).mean().item()
        clipped = ((prediction.clamp(0,1)-yt)**2).mean().item()
    params = []
    for i,layer in enumerate([model[0],model[2],model[4]],1):
        for name,tensor in [('weight',layer.weight),('bias',layer.bias)]:
            params.append((f'{name}_{i}',tensor.detach().numpy().flatten()))
    return model, params, raw, clipped

def load_existing_header(path, x, y):
    import torch
    from torch import nn
    text = Path(path).read_text()
    clean = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    params = []
    dimensions = []
    for name in ['bias_1','bias_2']:
        found = re.findall(rf'\bfloat\s+{name}\s*\[\s*\d*\s*\]\s*=\s*\{{([^}}]+)\}}', clean)
        if len(found)!=1: raise ValueError(f'{path}: missing or duplicate {name}')
        dimensions.append(len([v for v in found[0].split(',') if v.strip()]))
    if dimensions[0]!=dimensions[1] or dimensions[0]<=0: raise ValueError('Hidden layer dimensions must match')
    d=dimensions[0]
    sizes = {'weight_1':3*d, 'bias_1':d, 'weight_2':d*d, 'bias_2':d, 'weight_3':3*d, 'bias_3':3}
    for name, count in sizes.items():
        matches = re.findall(rf"\b(?:const\s+)?float\s+{name}\s*\[\s*\d*\s*\]\s*=\s*\{{([^}}]+)\}}", clean)
        if len(matches) != 1: raise ValueError(f"{name}: expected one flat float array")
        values = np.array([float(v.strip().rstrip('fF')) for v in matches[0].split(',') if v.strip()],dtype=np.float32)
        if len(values)!=count or not np.isfinite(values).all(): raise ValueError(f"{name}: invalid header dimensions or values")
        params.append((name,values))
    arrays = dict(params)
    model = nn.Sequential(nn.Linear(3,d),nn.ReLU(),nn.Linear(d,d),nn.ReLU(),nn.Linear(d,3))
    with torch.no_grad():
        for i, layer in enumerate([model[0],model[2],model[4]],1):
            layer.weight.copy_(torch.from_numpy(arrays[f'weight_{i}'].reshape(layer.weight.shape)))
            layer.bias.copy_(torch.from_numpy(arrays[f'bias_{i}']))
        model.eval()
        prediction=model(torch.from_numpy(x)); yt=torch.from_numpy(y)
        raw=((prediction-yt)**2).mean().item()
        clipped=((prediction.clamp(0,1)-yt)**2).mean().item()
    return model, params, raw, clipped


def header(params, storage):
    qualifier = 'const ' if storage=='const' else ''
    # Match the original Notebook: NumPy float32 str(), one array per line.
    return ''.join(f'{qualifier}float {name}[] = {{'+', '.join(map(str, np.asarray(values, dtype=np.float32)))+'};\n' for name,values in params)

# Log an instantaneous stack/heap separation, NOT total free RAM or a verified high-water mark.
DIAGNOSTICS = r'''
#include <unistd.h>
long moe3MinObservedGap = 2147483647L;
void moe3SampleMemory() {
    uintptr_t stack = (uintptr_t)__get_MSP();
    uintptr_t heap = (uintptr_t)sbrk(0);
    if (heap == (uintptr_t)-1 || heap > stack) return;
    long gap = (long)(stack - heap);
    if (gap < moe3MinObservedGap) moe3MinObservedGap = gap;
}
void moe3Report(const char *stage) {
    moe3SampleMemory();
    Serial.print("MOE3,"); Serial.print(stage);
    Serial.print(",model_bytes,");
    Serial.print(sizeof(weight_1)+sizeof(bias_1)+sizeof(weight_2)+sizeof(bias_2)+sizeof(weight_3)+sizeof(bias_3));
    Serial.print(",image_bytes,"); Serial.print(totalPixels * 3);
    Serial.print(",layer_arrays_bytes,"); Serial.print(4*(NN_HIDDEN_SIZE1+NN_HIDDEN_SIZE2));
    Serial.print(",min_observed_stack_heap_gap,"); Serial.println(moe3MinObservedGap);
}
'''

def sketch(template):
    required = ['void setup() {','float layer2[NN_HIDDEN_SIZE2];','    resetCalibration();\n    Serial.println();', '    if (!imageComplete) readAndProcess();']
    if any(s not in template for s in required): raise ValueError('Template changed; instrumentation markers not found')
    s = template.replace('void predict(', 'void moe3SampleMemory();\n\nvoid predict(',1)
    s = s.replace('float layer2[NN_HIDDEN_SIZE2];','float layer2[NN_HIDDEN_SIZE2];\n    moe3SampleMemory();',1)
    s = s.replace('void setup() {', DIAGNOSTICS+'\nvoid setup() {',1)
    s = s.replace('    resetCalibration();\n    Serial.println();','    moe3Report("image_allocated");\n    resetCalibration();\n    Serial.println();',1)
    s = s.replace('    if (!imageComplete) readAndProcess();', '''    if (!imageComplete) readAndProcess();
    static unsigned long lastMemoryLog = 0;
    if (millis() - lastMemoryLog >= 5000 && !imageComplete) {
        moe3Report("loop"); lastMemoryLog = millis();
    }''',1)
    return s

def memory_sections(obj):
    if isinstance(obj,dict):
        if 'memory_sections' in obj: return obj['memory_sections']
        if 'executable_sections_size' in obj: return obj['executable_sections_size']
        for value in obj.values():
            result = memory_sections(value)
            if result: return result
    return []

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--start',type=int,default=40)
    ap.add_argument('--step',type=int,default=20)
    ap.add_argument('--max-dim',type=int,default=400,help='Guard limit; reaching it is NOT a measured hardware limit')
    ap.add_argument('--epochs',type=int,default=50000)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--baseline-header',type=Path,default=DEFAULT_TEMPLATE.parent/'model_parameters.h',help='Existing NN4 40-d header; reused without training')
    ap.add_argument('--reuse-header',type=Path,action='append',default=[],help='Additional existing header; dimensions auto-detected. Repeat for multiple dimensions')
    ap.add_argument('--storage',choices=['ram','const'],default='ram')
    ap.add_argument('--cli',default=shutil.which('arduino-cli') or DEFAULT_CLI)
    ap.add_argument('--fqbn',default='arduino:renesas_uno:unor4wifi')
    ap.add_argument('--template',type=Path,default=DEFAULT_TEMPLATE)
    ap.add_argument('--output',type=Path)
    ap.add_argument('--prepare-only',action='store_true',help='Generate files without compiling; cannot determine a compile limit')
    args=ap.parse_args(argv)
    if min(args.start,args.step,args.epochs)<=0 or args.max_dim<args.start: ap.error('Invalid dimensions or epochs')
    if not args.prepare_only and not Path(args.cli).is_file(): ap.error('Arduino CLI not found; set --cli')
    # Check board/core availability before expensive training. Do not install or download anything.
    if not args.prepare_only:
        pre=subprocess.run([args.cli,'board','details','-b',args.fqbn,'--json'],capture_output=True,text=True)
        if pre.returncode: raise RuntimeError('Board/core preflight failed:\n'+pre.stdout+pre.stderr)
    x,y,sources=load_data()
    existing = {}
    candidates = [args.baseline_header]
    latest = ROOT/'model_parameters.h'
    if latest.is_file() and latest.resolve()!=args.baseline_header.resolve(): candidates.append(latest)
    candidates.extend(args.reuse_header)
    for path in candidates:
        loaded=load_existing_header(path,x,y)
        d=len(dict(loaded[1])['bias_1'])
        if d in existing:
            if existing[d]['bytes'] != path.read_bytes():
                raise ValueError(f'Duplicate different headers for d={d}: {existing[d]["path"]} and {path}. Resolve the source explicitly.')
            continue
        existing[d]={'path':str(path.resolve()),'bytes':path.read_bytes(),'loaded':loaded}
        print(f'Existing header registered: d={d}, {path}',flush=True)
    template=args.template.read_text()
    generated=sketch(template)
    out=args.output or ROOT/'result/MOE3Capacity'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    import torch
    manifest=dict(arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},sources=sources,
                  reused_headers={str(d):{'path':v['path'],'sha256':hashlib.sha256(v['bytes']).hexdigest()} for d,v in existing.items()},
                  template_sha256=hashlib.sha256(template.encode()).hexdigest(),python=sys.version,
                  torch=torch.__version__,numpy=np.__version__,note='Training MSE is not independent test MSE')
    if not args.prepare_only:
        manifest['cli_version']=subprocess.run([args.cli,'version'],capture_output=True,text=True).stdout
        manifest['board_details']=json.loads(pre.stdout)
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2,default=str))
    columns=['dimension','storage','model_source','header_sha256','parameters','model_bytes','header_text_bytes','layer_arrays_bytes','image_bytes_8x8',
             'train_mse_raw_01','train_mse_clipped_01','flash_bytes','flash_limit','static_ram_bytes','ram_limit',
             'compile_status','failure_reason','seconds','sketch']
    last_success=None
    with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=columns); writer.writeheader(); f.flush()
        for d in range(args.start,args.max_dim+1,args.step):
            started=time.time(); print(f'=== {d} dimensions ({args.storage}) ===',flush=True)
            if d in existing:
                model,params,raw,clipped=existing[d]['loaded']
                print(f'Reusing existing {d}-d header (no training):',existing[d]['path'],flush=True)
            else:
                model,params,raw,clipped=train(d,x,y,args.epochs,args.seed)
            name=f'moe3_d{d}_{args.storage}'; folder=out/name; folder.mkdir()
            (folder/(name+'.ino')).write_text(generated)
            hp=folder/'model_parameters.h'
            if d in existing:
                baseline_bytes=existing[d]['bytes']
                if args.storage=='ram':
                    if re.search(rb'\bconst\s+float',baseline_bytes): raise ValueError('RAM mode requires mutable float baseline arrays')
                    hp.write_bytes(baseline_bytes)
                else:
                    original=baseline_bytes.decode('utf-8')
                    hp.write_text(re.sub(r'\b(?:const\s+)?float(?=\s+(?:weight|bias)_[123]\s*\[)', 'const float', original))
            else: hp.write_text(header(params,args.storage))
            torch.save(model.state_dict(),folder/'model.pt')
            row=dict(dimension=d,storage=args.storage,model_source='existing_header' if d in existing else 'trained',
                     header_sha256=hashlib.sha256(hp.read_bytes()).hexdigest(),parameters=sum(v.size for _,v in params),model_bytes=4*sum(v.size for _,v in params),
                     header_text_bytes=hp.stat().st_size,layer_arrays_bytes=8*d,image_bytes_8x8=192,
                     train_mse_raw_01=raw,train_mse_clipped_01=clipped,compile_status='not_run',sketch=str(folder.resolve()))
            if not args.prepare_only:
                command=[args.cli,'compile','-b',args.fqbn,'--build-path',str((folder/'build').resolve()),'--json',str(folder.resolve())]
                result=subprocess.run(command,capture_output=True,text=True)
                (folder/'compile.stdout.json').write_text(result.stdout)
                (folder/'compile.stderr.log').write_text(result.stderr)
                (folder/'compile_command.json').write_text(json.dumps(command,ensure_ascii=False))
                row['compile_status']='pass' if result.returncode==0 else 'failed_review_log'
                if result.returncode:
                    combined=result.stdout+'\n'+result.stderr
                    if re.search(r'will not fit in region|region .*(?:overflowed|is full)|not enough memory|data section exceeds',combined,re.I):
                        row['failure_reason']='linker_memory_capacity'
                    else: row['failure_reason']='other_error_review_log'
                try:
                    report=json.loads(result.stdout)
                    for section in memory_sections(report):
                        n=section.get('name','').lower(); size=section.get('size'); maximum=section.get('max_size')
                        if n in ('text','flash'): row.update(flash_bytes=size,flash_limit=maximum)
                        elif n in ('data','ram'): row.update(static_ram_bytes=size,ram_limit=maximum)
                except json.JSONDecodeError: pass
            row['seconds']=round(time.time()-started,2); writer.writerow(row);f.flush();print(row,flush=True)
            if row['compile_status']=='failed_review_log':
                print(f'STOP: d={d} failed, previous success={last_success}. Review log: failure may be unrelated to memory.',flush=True)
                break
            if row['compile_status']=='pass':last_success=d
        else:print('Guard limit reached; no compile failure observed. Increase --max-dim if required.',flush=True)
    print('Results:',out.resolve(),flush=True)
    return out

if __name__=='__main__':main()
