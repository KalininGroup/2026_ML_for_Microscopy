"""Read a PyTorch state_dict (.pt zip) with numpy only, no torch needed."""
import pickle, zipfile, collections
import numpy as np

DT = {'FloatStorage': np.float32, 'HalfStorage': np.float16, 'DoubleStorage': np.float64, 'LongStorage': np.int64, 'IntStorage': np.int32}


def load_state_dict(path):
    z = zipfile.ZipFile(path)
    root = z.namelist()[0].split('/')[0]
    order = z.read(f'{root}/byteorder').decode() if f'{root}/byteorder' in z.namelist() else 'little'
    end = '<' if order == 'little' else '>'

    class _Storage:
        def __init__(s, name): s.name = name

    def rebuild(storage, offset, size, stride, *rest):
        a = storage[offset:]
        if not size: return a[:1].reshape(()).copy()
        # strided view, then a contiguous copy
        return np.lib.stride_tricks.as_strided(a, shape=size, strides=[s * a.itemsize for s in stride]).copy()

    class U(pickle.Unpickler):
        def find_class(s, mod, name):
            if mod == 'torch._utils' and name == '_rebuild_tensor_v2': return rebuild
            if mod == 'collections' and name == 'OrderedDict': return collections.OrderedDict
            if mod == 'torch' and name in DT: return _Storage(name)
            raise pickle.UnpicklingError(f'refusing to load {mod}.{name}')   # nothing else may run
        def persistent_load(s, pid):
            _, kind, key, _loc, _n = pid
            return np.frombuffer(z.read(f'{root}/data/{key}'), dtype=np.dtype(DT[kind.name]).newbyteorder(end))

    return U(z.open(f'{root}/data.pkl')).load()


if __name__ == '__main__':
    import sys
    for k, v in load_state_dict(sys.argv[1]).items(): print(k, v.shape, v.dtype)
