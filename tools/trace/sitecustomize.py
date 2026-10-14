import os, builtins
LOG = os.environ.get("TRACE_LOG")
if LOG:
    _seen = set()
    def _rec(p):
        try:
            p = os.path.abspath(os.fspath(p))
        except Exception:
            return
        if p in _seen or not os.path.isfile(p) or "/site-packages/" in p or "/Cellar/" in p:
            return
        _seen.add(p)
        with open(LOG, "a") as f:
            f.write(p + "\t" + os.path.realpath(p) + "\n")
    _open = builtins.open
    def open(file, mode="r", *a, **k):
        if isinstance(file, (str, bytes, os.PathLike)) and "r" in mode and "w" not in mode and "a" not in mode and "+" not in mode:
            _rec(file)
        return _open(file, mode, *a, **k)
    builtins.open = open
    try:
        import pandas as pd
        for name in ("read_parquet", "read_csv", "read_feather"):
            fn = getattr(pd, name)
            def mk(fn):
                def w(path, *a, **k):
                    if isinstance(path, (str, os.PathLike)): _rec(path)
                    return fn(path, *a, **k)
                return w
            setattr(pd, name, mk(fn))
    except Exception:
        pass
    try:
        import pyarrow.parquet as pq
        _rt = pq.read_table
        def rt(source, *a, **k):
            if isinstance(source, (str, os.PathLike)): _rec(source)
            return _rt(source, *a, **k)
        pq.read_table = rt
        _pf = pq.ParquetFile.__init__
        def pfi(self, source, *a, **k):
            if isinstance(source, (str, os.PathLike)): _rec(source)
            return _pf(self, source, *a, **k)
        pq.ParquetFile.__init__ = pfi
    except Exception:
        pass
    try:
        import numpy as np
        _nl = np.load
        def nl(file, *a, **k):
            if isinstance(file, (str, os.PathLike)): _rec(file)
            return _nl(file, *a, **k)
        np.load = nl
    except Exception:
        pass
    try:
        import lightgbm as lgb
        _bi = lgb.Booster.__init__
        def bi(self, params=None, train_set=None, model_file=None, *a, **k):
            if model_file is not None: _rec(model_file)
            return _bi(self, params, train_set, model_file, *a, **k)
        lgb.Booster.__init__ = bi
    except Exception:
        pass
