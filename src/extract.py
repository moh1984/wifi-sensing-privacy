import sys, os, glob
from unrar.cffi import rarfile
src, dst = sys.argv[1], sys.argv[2]
for f in sorted(glob.glob(os.path.join(src, "*.rar"))):
    name = os.path.basename(f)[:-4]
    out = os.path.join(dst, name); os.makedirs(out, exist_ok=True)
    rf = rarfile.RarFile(f); n = 0
    for info in rf.infolist():
        fn = info.filename.replace("\\", "/")
        if fn.endswith("/") or info.file_size == 0: continue
        p = os.path.normpath(os.path.join(out, fn))
        assert p.startswith(out)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "wb") as o: o.write(rf.read(info)); n += 1
    print(name, n)
