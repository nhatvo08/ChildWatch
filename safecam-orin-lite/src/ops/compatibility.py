"""PC/Orin Lite contract. No Jetson engine is built or loaded here."""
import yaml
from src.ops.lab import ROOT,config


def check_contract(**overrides):
    pc = config()
    orin = yaml.safe_load((ROOT/"configs/config.orin_lite.yaml").read_text("utf8"))
    opts = orin["pipeline"] | overrides
    expected = dict(input_size=pc["size"],top_k_pairs=pc["top_k"],
                    window_sec=pc["window"],stride_sec=pc["stride"],
                    tier2b_video_enabled=False)
    for key,value in expected.items():
        if opts[key] != value:
            raise ValueError(f"Cấu hình Orin không khớp PC · {key}")
    channels = opts["channels"]
    if (not channels["kinetic_K"] or not channels["bullying_B"] or channels["weapon_W"]
            or channels["fall_rule_F"] or pc["samples"]!=48 or orin["privacy"]["async_mp4_enabled"]
            or orin["privacy"]["keyframes_per_event"]!=3
            or not orin["device"]["shadow_mode"] or orin["privacy"]["audio_enabled"]
            or not 1 <= opts["max_batch_size"] <= 3):
        raise ValueError("Sai cấu hình Lite")
    return pc


if __name__ == "__main__":
    print(check_contract())
    print("Chưa đo TensorRT trên Jetson. Cần chạy SOP-03 trên bo mạch đích.")
