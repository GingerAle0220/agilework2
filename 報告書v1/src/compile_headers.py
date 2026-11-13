"""Measure Arduino build size for user-supplied sketch/header pairs."""
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TEMPLATE = ROOT.parent.parent / '2周目/ajairu1_neural-bottan3/ajairu1_neural-bottan3.ino'
DEFAULT_CLI = '/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli'
DEFAULT_BOARD = 'arduino:renesas_uno:unor4wifi'


def resolve(path):
    return (ROOT / Path(path).expanduser()).resolve()


def check_dimension(data, dimension):
    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', data.decode('utf-8-sig'), flags=re.S)
    found = {}
    for name in ('bias_1', 'bias_2'):
        match = re.search(rf'\b{name}\s*\[\s*(\d*)\s*\]\s*=\s*\{{([^{{}}]*)\}}', text)
        if match:
            size, values = match.groups()
            found[name] = int(size) if size else len([v for v in values.split(',') if v.strip()])
    for name, size in found.items():
        if size != dimension:
            raise ValueError(f'{name}: 指定次元 {dimension}，配列サイズ {size}')
    return 'verified' if len(found) == 2 else 'unverified'


def sections(obj):
    if isinstance(obj, dict):
        for key in ('executable_sections_size', 'memory_sections'):
            if isinstance(obj.get(key), list):
                return obj[key]
        for child in obj.values():
            found = sections(child)
            if found:
                return found
    return []


def compile_case(case, row, cli, fqbn):
    d = case['dimension']
    if type(d) is not int or d <= 0:
        raise ValueError('次元数は正の整数で指定してください')
    sketch = resolve(case['sketch'])
    header = resolve(case['header'])
    if sketch.suffix.lower() != '.ino' or not sketch.is_file():
        raise ValueError(f'スケッチが見つかりません: {sketch}')
    data = header.read_bytes()
    row['header_sha256'] = hashlib.sha256(data).hexdigest()
    row['dimension_check'] = check_dimension(data, d)
    text = sketch.read_text(encoding='utf-8-sig')
    include = case.get('include')
    if not include:
        names = re.findall(r'^\s*#\s*include\s*"([^"]+)"', text, re.M)
        models = [n for n in names if Path(n).name.startswith('model_parameters') and n.endswith('.h')]
        if len(models) != 1:
            raise ValueError('ヘッダの取込名を自動判定できません．CASESのincludeを指定してください')
        include = models[0]
    target = Path(include)
    if target.is_absolute() or '..' in target.parts or target.suffix.lower() != '.h':
        raise ValueError('includeにはスケッチ内の相対.hパスを指定してください')
    row['include'] = include
    with TemporaryDirectory(prefix='header-compile-') as tmp:
        work = Path(tmp) / sketch.stem
        work.mkdir()
        for file in sketch.parent.iterdir():
            if file.is_file() and file.suffix.lower() in {'.ino', '.h', '.hpp', '.c', '.cpp', '.cc', '.s'}:
                shutil.copy2(file, work / file.name)
        if (sketch.parent / 'src').is_dir():
            shutil.copytree(sketch.parent / 'src', work / 'src')
        (work / target).parent.mkdir(parents=True, exist_ok=True)
        (work / target).write_bytes(data)
        result = subprocess.run(
            [cli, 'compile', '-b', fqbn, '--build-path', str(Path(tmp) / 'build'), '--json', str(work)],
            capture_output=True, text=True,
        )
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        report = {}
    for section in sections(report):
        name = section.get('name', '').lower()
        if name in ('text', 'flash'):
            row.update(flash_bytes=section.get('size'), flash_limit=section.get('max_size'))
        elif name in ('data', 'ram'):
            row.update(static_ram_bytes=section.get('size'), ram_limit=section.get('max_size'))
    row['status'] = 'pass' if result.returncode == 0 else 'failed'
    if result.returncode:
        error = '\n'.join(filter(None, [str(report.get('compiler_err') or ''), result.stderr, str(report.get('error') or '')]))
        if not error.strip():
            error = result.stdout
        row['failure_reason'] = ('memory_capacity' if re.search(
            r'will not fit in region|region .*overflowed|not enough memory|data section exceeds|sketch too big',
            error, re.I) else 'compile_error')
        lines = [s.strip() for s in error.splitlines() if s.strip()]
        relevant = [s for s in lines if re.search(r'error|overflow|will not fit', s, re.I)]
        row['error_detail'] = ' | '.join((relevant or lines)[:4])[:1000]
    elif row.get('flash_bytes') is None or row.get('static_ram_bytes') is None:
        row['error_detail'] = 'コンパイル成功．容量情報を取得できませんでした．'


def run(cases, output=None, cli=None, fqbn=DEFAULT_BOARD, template=DEFAULT_TEMPLATE, stop_on_failure=False):
    """Compile each case without training or uploading; retain only summary.csv."""
    if not cases:
        raise ValueError('CASESに1件以上指定してください')
    cli = str(cli or shutil.which('arduino-cli') or DEFAULT_CLI)
    if not Path(cli).is_file():
        raise FileNotFoundError(f'Arduino CLIがありません: {cli}')
    output = resolve(output) if output else ROOT / 'result/MOE3HeaderCompile' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True, exist_ok=False)
    columns = [
        'name', 'dimension', 'dimension_check', 'header_source', 'header_sha256',
        'sketch', 'include', 'fqbn', 'flash_bytes', 'flash_limit', 'static_ram_bytes',
        'ram_limit', 'status', 'failure_reason', 'error_detail',
    ]
    with (output / 'summary.csv').open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for entry in cases:
            if isinstance(entry, dict):
                case = entry
            else:
                d, path = entry
                case = dict(name=f'd{d}', dimension=d, header=path, sketch=template)
            row = dict(name=case.get('name', ''), dimension=case.get('dimension', ''),
                       header_source=str(case.get('header', '')), sketch=str(case.get('sketch', '')), fqbn=fqbn)
            try:
                row['header_source'] = str(resolve(case['header']))
                row['sketch'] = str(resolve(case['sketch']))
                print(f"Compiling {row['name']} (d={row['dimension']})", flush=True)
                compile_case(case, row, cli, fqbn)
            except (KeyError, ValueError, OSError) as exc:
                row.update(status='failed', failure_reason='input_error', error_detail=str(exc))
            writer.writerow(row)
            stream.flush()
            print(f"  {row['status']}: Flash={row.get('flash_bytes', '—')} B / SRAM={row.get('static_ram_bytes', '—')} B", flush=True)
            if row.get('error_detail'):
                print('  ' + row['error_detail'], flush=True)
            if stop_on_failure and row['status'] == 'failed':
                break
    print('Saved:', output / 'summary.csv')
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--header', nargs=2, action='append', metavar=('DIMENSION', 'PATH'), required=True)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--cli')
    ap.add_argument('--fqbn', default=DEFAULT_BOARD)
    ap.add_argument('--template', type=Path, default=DEFAULT_TEMPLATE)
    ap.add_argument('--stop-on-failure', action='store_true')
    a = ap.parse_args()
    run([(int(d), p) for d, p in a.header], a.output, a.cli, a.fqbn, a.template, a.stop_on_failure)


if __name__ == '__main__':
    main()
