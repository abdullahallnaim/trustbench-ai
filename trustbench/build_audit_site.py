"""Embed measured results; the generated HTML works without network or API."""
import argparse
import json
from pathlib import Path
from .audit import PROXIES, DESIGNS, FRACTIONS

ROOT=Path(__file__).resolve().parents[1]


def compact(s):
    def row(d):
        return [d['n'],[round(d['proxy_mae'][m],6) for m in PROXIES],
                [[round(d['audit_rmse'][str(f)][m],6) for m in DESIGNS] for f in FRACTIONS]]
    return dict(status=s['status'],n=s['n'],datasets=s['datasets'],seeds=s['seeds'],environment=s['environment'],
                proxies=list(PROXIES),designs=list(DESIGNS),fractions=list(FRACTIONS),
                groups={'all_stress':row(s['macro']),**{k:row(v) for k,v in s['by_dataset'].items()},
                        **{'family_'+k:row(v) for k,v in s['by_family'].items()}},concept_check=s['concept_check'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary',type=Path,default=ROOT/'research/v2/audit_summary.json')
    p.add_argument('--out',type=Path,default=ROOT/'site/audit.html')
    args=p.parse_args(); s=compact(json.loads(args.summary.read_text()))
    args.summary.with_name('audit_compact.json').write_text(json.dumps(s,ensure_ascii=True,separators=(',',':'))+'\n')
    template=(ROOT/'site/audit_template.html').read_text()
    args.out.write_text(template.replace('__AUDIT_JSON__',json.dumps(s,ensure_ascii=True,separators=(',',':')).replace('<','\\u003c')),encoding='utf-8')


if __name__=='__main__': main()
