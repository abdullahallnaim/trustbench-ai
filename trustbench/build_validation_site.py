"""Create standalone validation explorer from measured JSON."""
import argparse
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--summary',type=Path,default=ROOT/'research/v2/validation_summary.json');p.add_argument('--out',type=Path,default=ROOT/'site/validation.html');a=p.parse_args()
    data=json.loads(a.summary.read_text()); template=(ROOT/'site/validation_template.html').read_text()
    a.out.write_text(template.replace('__VALIDATION_JSON__',json.dumps(data,ensure_ascii=True,separators=(',',':')).replace('<','\\u003c')),encoding='utf-8')

if __name__=='__main__':main()
