# pth2onnx.py
import torch
import argparse
from neural_style.transformer_net import TransformerNet

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", type=str,
                    help="Input checkpoint (.model or .pth)")
    ap.add_argument("--name", type=str, default = "model",
                    help="Base name for ONNX output (ex: wave → wave.onnx)")
    args = ap.parse_args()

    ckpt_path = args.ckpt
    onnx_out  = args.name + ".onnx"

    device = torch.device("cpu")

    # 1) 모델 로드
    model = TransformerNet().to(device)
    state_dict = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    # 2) 더미 입력 (fast_neural_style 기본 256x256)
    dummy = torch.randn(1, 3, 256, 256, device=device)

    # 3) ONNX export - legacy exporter + opset 12
    torch.onnx.export(
        model,
        dummy,
        onnx_out,
        input_names=["input"],
        output_names=["output"],
        opset_version=12,
        do_constant_folding=True,
        dynamic_axes=None,
        dynamo=False,     # legacy exporter 사용
    )

    print(f"[INFO] Exported ONNX -> {onnx_out}")


if __name__ == "__main__":
    main()

