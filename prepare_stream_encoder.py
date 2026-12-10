"""Prepare the optional CPU streaming encoder from the installed SraVaani weights."""
import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic

from sravaani import encoder_identity, streaming_encoder


def prepare(root):
    source = root / "encoder-sravaani.onnx"
    destination = root / "stream-int8"
    if streaming_encoder(source) != source:
        return destination
    if destination.exists():
        raise FileExistsError(f"Move the stale or incomplete {destination} aside before rebuilding.")
    identity = encoder_identity(source)
    with TemporaryDirectory(dir=root) as tmp:
        scratch = Path(tmp)
        # Shape inference and quantization can work on a small graph after
        # externalizing the large initializers into a private temporary file.
        graph = onnx.load_model(str(source))
        index = scratch / "base.onnx"
        onnx.save_model(graph, str(index), save_as_external_data=True,
                        all_tensors_to_one_file=True, location="weights.bin", size_threshold=4096)
        del graph
        gc.collect()
        candidate = scratch / "stream-int8"
        candidate.mkdir()
        quantize_dynamic(index, candidate / "encoder.onnx", op_types_to_quantize=["MatMul"],
                         per_channel=True, weight_type=QuantType.QInt8, use_external_data_format=True,
                         extra_options={"MatMulConstBOnly": True})
        if encoder_identity(source) != identity:
            raise RuntimeError("The source encoder changed during preparation.")
        onnx.checker.check_model(str(candidate / "encoder.onnx"))
        (candidate / "source.json").write_text(json.dumps(identity), encoding="utf8")
        candidate.rename(destination)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path,
                        default=Path(__file__).resolve().parent / "models/sravaani_onnx")
    print(prepare(parser.parse_args().model_dir))
