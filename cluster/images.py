"""Packs a directory tree as a one-layer container image, without a registry or a container builder."""
import hashlib, io, json, os, sys, tarfile


def pack(name, root, config, out):
    layer = out + '.layer'
    with tarfile.open(layer, 'w') as t: t.add(root, arcname='.', recursive=True)
    with open(layer, 'rb') as f: digest = hashlib.file_digest(f, 'sha256').hexdigest()
    c = json.dumps({'architecture': 'amd64', 'os': 'linux', 'config': config, 'rootfs': {'type': 'layers', 'diff_ids': ['sha256:' + digest]}}).encode()
    cn = hashlib.sha256(c).hexdigest() + '.json'
    with tarfile.open(out, 'w') as t:
        t.add(layer, arcname='l/layer.tar')
        for n, b in ((cn, c), ('manifest.json', json.dumps([{'Config': cn, 'RepoTags': [name], 'Layers': ['l/layer.tar']}]).encode())):
            i = tarfile.TarInfo(n); i.size = len(b); t.addfile(i, io.BytesIO(b))
    os.remove(layer)


work, user = sys.argv[1:3]
pack('docker.io/library/shop:1', f'{work}/shoproot', {'Entrypoint': ['/shop'], 'User': '65534:65534'}, f'{work}/shop.tar')
pack('docker.io/library/pg:1', f'{work}/pgroot', {'Entrypoint': ['/usr/lib/postgresql/16/bin/postgres', '-D', '/data/pg'], 'User': user}, f'{work}/pg.tar')
os.chmod(f'{work}/pg.tar', 0o600)                      # holds the password hash
