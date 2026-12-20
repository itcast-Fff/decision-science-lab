"""Optional cross-check of C++17 top-k against NumPy in double precision."""
import io
from pathlib import Path
import subprocess
import sys
import numpy as np
from common import DATA


def compare(executable, users, videos, k):
    stream = io.StringIO()
    stream.write(f"{len(users)} {len(videos)} {users.shape[1]} {k}\n")
    np.savetxt(stream,users,fmt="%.17g")
    np.savetxt(stream,videos,fmt="%.17g")
    output = subprocess.check_output([str(Path(executable).resolve())],input=stream.getvalue(),text=True)
    actual = np.fromstring(output,sep=" ",dtype=int).reshape(len(users),k)
    ref = np.argsort(-(users.astype(float)@videos.astype(float).T),axis=1,kind="stable")[:,:k]
    np.testing.assert_array_equal(actual,ref)


def main():
    exe = sys.argv[1]
    compare(exe,np.array([[1.,0.]]),np.array([[0.,2.],[1.,1.],[1.,0.]]),2)
    with np.load(DATA/"rec_vectors.npz") as f:
        indices = np.random.default_rng(2026).choice(len(f["user"]),128,replace=False)
        compare(exe,f["user"][indices],f["video"],10)
    print("C++17 / NumPy: all 128 x 10 positions match; tied-score case OK.")


if __name__=="__main__":
    main()
