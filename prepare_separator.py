"""Build and verify the optional CPU SepFormer graph offline."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from playback.separate import DIGESTS


def check(path, key):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGESTS[key]:
            raise ValueError(f"Unexpected digest for {key}")


def main():
    from onnxruntime.quantization import quantize_dynamic, QuantType
    folder = Path(__file__).resolve().parent / ".local-demo"
    source = folder / "libri3mix.onnx"
    target = folder / "libri3mix-int8.onnx"
    check(source, "libri3mix")
    with TemporaryDirectory(dir=folder) as directory:
        graph = Path(directory) / target.name
        quantize_dynamic(str(source), str(graph), weight_type=QuantType.QInt8,
                         op_types_to_quantize=["MatMul"], extra_options={"MatMulConstBOnly": True})
        check(graph, "libri3mix-int8")
        graph.replace(target)


if __name__ == "__main__":
    main()
