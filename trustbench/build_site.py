"""Embed a benchmark report in the standalone offline dashboard."""
import argparse
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def build(report=ROOT/'site'/'results.json',output=ROOT/'site'/'index.html'):
    data=json.loads(Path(report).read_text(encoding='utf-8'))
    safe=json.dumps(data,separators=(',',':'),allow_nan=False).replace('<','\\u003c')
    template=(ROOT/'site'/'template.html').read_text(encoding='utf-8')
    Path(output).write_text(template.replace('__REPORT_JSON__',safe),encoding='utf-8')
    return Path(output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--report',type=Path,default=ROOT/'site'/'results.json');p.add_argument('--out',type=Path,default=ROOT/'site'/'index.html');a=p.parse_args();print(build(a.report,a.out))
