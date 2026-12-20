"""Read a PyTorch .pt file (zip format) of state dicts into NumPy arrays, without PyTorch."""
import collections
import io
import pickle
import zipfile

import numpy as np

_DTYPES = {
    "FloatStorage": np.float32, "DoubleStorage": np.float64, "HalfStorage": np.float16,
    "LongStorage": np.int64, "IntStorage": np.int32, "ShortStorage": np.int16,
    "CharStorage": np.int8, "ByteStorage": np.uint8, "BoolStorage": np.bool_,
}


class _StorageType:
    def __init__(self, name):
        self.dtype = _DTYPES[name]


def _rebuild_tensor_v2(storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
    arr = storage
    if len(size) == 0:
        return np.array(arr[offset])
    itemsize = arr.dtype.itemsize
    return np.lib.stride_tricks.as_strided(arr[offset:], shape=tuple(size),
                                           strides=tuple(s * itemsize for s in stride)).copy()


def _rebuild_parameter(data, requires_grad, hooks):
    return data


def load(path_or_bytes):
    zf = zipfile.ZipFile(path_or_bytes if not isinstance(path_or_bytes, bytes) else io.BytesIO(path_or_bytes))
    names = zf.namelist()
    root = names[0].split("/")[0]
    storages = {}

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == "torch" and name in _DTYPES:
                return _StorageType(name)
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2
            if module == "torch._utils" and name == "_rebuild_parameter":
                return _rebuild_parameter
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")

        def persistent_load(self, pid):
            kind, storage_type, key, location, numel = pid
            assert kind == "storage"
            if key not in storages:
                raw = zf.read(f"{root}/data/{key}")
                storages[key] = np.frombuffer(raw, dtype=storage_type.dtype).copy()
            return storages[key]

    return Unpickler(io.BytesIO(zf.read(f"{root}/data.pkl"))).load()
