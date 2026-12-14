"""Downloads an open-access PhysioNet folder (recursively) with parallel connections. Where PhysioNet mirrors the project
in its open-data bucket on AWS (physionet-open), files are listed and fetched from there (faster); otherwise PhysioNet's
own directory listings are used. Either way every stored file is fetched, whatever the RECORDS files say. Files already present with the listed size
are skipped, so a partial download can simply be restarted.
usage: python scripts/fetch_physionet.py <url ending in /> <destination folder> [threads]"""
import sys, os, re, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
ROW = re.compile(r'<a href="([^"?]+)">[^<]*</a>\s+\S+\s+\S+\s+(\d+|-)')
def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Wget/1.21'}), timeout=120) as r: return r.read()
        except Exception:
            if k == tries - 1: raise
            time.sleep(2 * (k + 1))
def listing(url):
    html = get(url).decode('utf-8', 'replace'); files, dirs = [], []
    for name in re.findall(r'<a href="([^"?]+)">', html):
        if name.startswith('..') or name.startswith('/') or '://' in name: continue
        (dirs if name.endswith('/') else files).append(name)
    sizes = {m.group(1): int(m.group(2)) for m in ROW.finditer(html) if m.group(2) != '-'}
    return [(f, sizes.get(f)) for f in files], dirs
def crawl(url, dest, out):
    files, dirs = listing(url)
    out += [(url + f, os.path.join(dest, f), s) for f, s in files]
    for d in dirs: crawl(url + d, os.path.join(dest, d), out)
    return out
S3 = 'https://physionet-open.s3.amazonaws.com'
def s3_jobs(url, dest):
    m = re.match(r'https://physionet\.org/files/(.+)$', url)
    if not m: return []
    prefix, out, token = m.group(1), [], None
    while True:
        q = S3 + '/?list-type=2&prefix=' + urllib.parse.quote(prefix) + ('&continuation-token=' + urllib.parse.quote(token) if token else '')
        x = get(q).decode()
        for key, size in re.findall(r'<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>', x):
            out.append((S3 + '/' + urllib.parse.quote(key), os.path.join(dest, key[len(prefix):]), int(size)))
        token = (re.findall(r'<NextContinuationToken>([^<]+)</NextContinuationToken>', x) or [None])[0]
        if not token: return out
def fetch(job):
    url, path, size = job
    if os.path.exists(path) and (size is None or os.path.getsize(path) == size): return 0
    os.makedirs(os.path.dirname(path), exist_ok=True); data = get(url)
    if size is not None and len(data) != size: raise IOError(f'size mismatch {url}')
    open(path + '.part', 'wb').write(data); os.replace(path + '.part', path); return len(data)
if __name__ == '__main__':
    url, dest = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    t0 = time.time(); jobs = s3_jobs(url, dest); src = 'AWS open-data mirror'
    if not jobs: jobs = crawl(url, dest, []); src = 'PhysioNet'
    print(f'{len(jobs)} files listed under {url} (source: {src})', flush=True)
    done = got = 0
    with ThreadPoolExecutor(n) as ex:
        for b in ex.map(fetch, jobs):
            done += 1; got += b
            if done % 2000 == 0: print(f'  {done}/{len(jobs)} files, {got / 1e6:.0f} MB, {time.time() - t0:.0f} s', flush=True)
    print(f'done: {len(jobs)} files ({got / 1e6:.0f} MB downloaded) in {time.time() - t0:.0f} s', flush=True)
