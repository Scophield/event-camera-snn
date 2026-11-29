"""Fetch public N-MNIST archives, verify published Tonic MD5 checksums."""
import hashlib, json, pathlib, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
FILES = {
    'train': ('39c25547-014b-4137-a934-9d29fa53c7a0', '20959b8e626244a1b502305a9e6e2031'),
    'test': ('05a4d654-7e03-4c15-bdfa-9bb2bcbea494', '69ca8762b2fe404d9b9bad1103e97832'),
}

def download(name, file_id, expected):
    out = ROOT / 'data' / (name + '.zip')
    out.parent.mkdir(exist_ok=True)
    url = 'https://data.mendeley.com/public-files/datasets/468j46mzdv/files/' + file_id + '/file_downloaded'
    start = time.time()
    if not out.exists():
        partial = out.with_suffix('.partial')
        req = urllib.request.Request(url, headers={'User-Agent': 'EventSNNResearch/1.0'})
        with urllib.request.urlopen(req, timeout=60) as response, partial.open('wb') as f:
            total = response.headers.get('Content-Length')
            print(json.dumps({'event':'start','name':name,'bytes':total,'url':url}), flush=True)
            size, last = 0, time.time()
            while True:
                block = response.read(1024 * 1024)
                if not block: break
                f.write(block); size += len(block)
                if time.time() - last > 15:
                    print(json.dumps({'event':'progress','name':name,'bytes':size,'seconds':time.time()-start}),flush=True)
                    last = time.time()
        partial.replace(out)
    md5 = hashlib.md5(); sha = hashlib.sha256()
    with out.open('rb') as f:
        while True:
            block = f.read(4*1024*1024)
            if not block: break
            md5.update(block); sha.update(block)
    record = {'dataset':'N-MNIST','split':name,'url':url,'doi':'10.17632/468j46mzdv.1',
              'bytes':out.stat().st_size,'md5':md5.hexdigest(),'expected_md5':expected,
              'sha256':sha.hexdigest(),'elapsed_seconds':time.time()-start,
              'verified':md5.hexdigest()==expected}
    (out.with_suffix('.provenance.json')).write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(json.dumps(record),flush=True)
    assert record['verified'], 'Archive checksum mismatch'

if __name__ == '__main__':
    import sys
    names = sys.argv[1:] or ['test','train']
    for name in names: download(name,*FILES[name])
