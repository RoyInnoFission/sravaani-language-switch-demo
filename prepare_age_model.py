"""Convert the pinned VANPY age weights into a NumPy-only runtime artifact."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import pickle

import numpy as np

REVISION = "1d2356ac55f51fbd3f327f1b9260860decb21233"
HASHES = {
    "model.joblib": "91e2be1f70d14cbff46fc26b84e521b6887a101ace32e573af90a2b248d30369",
    "scaler.joblib": "41515fd50d331ccbc06750cef97d38c63660d07c3406c7566092916534a54b19",
    "config.json": "3edb57bd0e2d9dd874451b1d1aeebd30cd8506a98b9201c03a172a7761bca341",
}


def verify(source, name):
    data = (source / name).read_bytes()
    if sha256(data).hexdigest() != HASHES[name]:
        raise ValueError(f"{name} does not match the publisher's pinned revision")
    return data


def load_weights(data):
    from joblib.numpy_pickle import NumpyUnpickler

    allowed = {
        ("_codecs", "encode"),
        ("joblib.numpy_pickle", "NumpyArrayWrapper"),
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy.core.multiarray", "scalar"),
        ("sklearn.svm._classes", "SVR"),
        ("sklearn.preprocessing._data", "StandardScaler"),
    }

    class WeightReader(NumpyUnpickler):
        def find_class(self, module, name):
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"Unexpected model type: {module}.{name}")
            return super().find_class(module, name)

    return WeightReader("", io.BytesIO(data), ensure_native_byte_order=True).load()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "models/speech-selection/vanpy_age_svr.npz")
    args = parser.parse_args()
    config = json.loads(verify(args.source, "config.json"))
    if config["feature_names"] != [f"{i}_speechbrain_embedding" for i in range(192)]:
        raise ValueError("The age model expects a different embedding")
    model = load_weights(verify(args.source, "model.joblib"))
    scaler = load_weights(verify(args.source, "scaler.joblib"))
    if model.kernel != "rbf" or model.support_vectors_.shape[1] != 192:
        raise ValueError("Unexpected age model kernel or input dimension")
    if list(scaler.feature_names_in_) != config["feature_names"]:
        raise ValueError("The scaler and age model use different embedding orders")
    np.savez_compressed(args.output, support=model.support_vectors_, weights=model.dual_coef_[0],
                        intercept=model.intercept_[0], gamma=model._gamma, mean=scaler.mean_,
                        scale=scaler.scale_, revision=REVISION)
    print(f"Prepared {args.output}")


if __name__ == "__main__":
    main()
