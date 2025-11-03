# export_from_ckpt.py
import torch, importlib, argparse, json
import torch.nn as nn
import os

def load_model_from_ckpt(ckpt_path, model_spec, model_kwargs):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    q_obj = ckpt.get("q", None)
    if q_obj is None:
        raise RuntimeError(f"'q' not found. Keys: {list(ckpt.keys())}")

    # Case 1: checkpoint stored the full module under 'q'
    if isinstance(q_obj, nn.Module):
        model = q_obj
        model.eval()
        return model

    # Case 2: it's a state_dict — instantiate your class then load weights
    mod_name, cls_name = model_spec.split(":")
    Mod = getattr(importlib.import_module(mod_name), cls_name)
    kwargs = json.loads(model_kwargs) if model_kwargs else {}
    model = Mod(**kwargs)
    state_dict = q_obj.get("state_dict", q_obj) if isinstance(q_obj, dict) else q_obj
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", required=False, help="e.g. models.qnet:QNet")
    ap.add_argument("--model-kwargs", default=None, help='JSON, e.g. {"num_actions":8}')
    ap.add_argument("--outdir", default="artifacts")
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--in-ch", type=int, default=3)
    args = ap.parse_args()

    model = load_model_from_ckpt(args.ckpt, args.model, args.model_kwargs)

    os.makedirs(args.outdir, exist_ok=True)

    # A) save full module (easy Python playback)
    torch.save(model, f"{args.outdir}/treechop_ep1075_full.pt")

    # B) save state_dict (safe & small)
    torch.save(model.state_dict(), f"{args.outdir}/treechop_ep1075_state.pt")

    # C) save TorchScript (portable)
    ex = torch.zeros(1, args.in_ch, args.height, args.width)
    try:
        ts = torch.jit.trace(model, ex)
    except Exception:
        ts = torch.jit.script(model)  # try script if trace fails
    ts.save(f"{args.outdir}/treechop_ep1075_ts.pt")

    print("Exported to:", args.outdir)