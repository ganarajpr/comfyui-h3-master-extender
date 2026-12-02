"""pi-H3 adapter recipes: named, tested values for the extender's pih3_adapter_json socket.
Connect "MiniMax H3 pi-H3 Recipe" -> pih3_adapter_json. Each recipe is a JSON string the engine already accepts
(see pdd_pure_engine.parse_pih3_adapter_json). Numbers are from ~/Projects/h3-model-eval (founder eval, 2026-12-02)."""
import json

PIH3_RECIPES = {
    "stock (adapter as shipped)": "",
    # Egyptian 720p: range 9.7 -> 32.2 dB, quiet floor -25.8 -> -51.2 dB, hiss -42.7 -> -47.5; kunoichi: edge width 5.07 -> 4.86 px,
    # detail 1.71 -> 2.95x Pika, final-cut contact kept. Known open issue: saturation 1.20 -> 1.43x Pika.
    "4-step audio fix + cinematic (2026-12-02 best)": '{"keep_base_audio_out": true, "audio_channel_mix": {"k": 512, "mix": -0.6, "parts": ["scale"]}, "audio_mod_mix": {"blocks": "0-49", "mix": -0.3, "parts": ["gate", "scale", "shift"]}, "audio_neuron_full": {"map": "lm0_egypt.json", "top": 0.1, "blocks": "46-49", "mix": 0}, "pre_loras": [["h3\\\\minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors", 0.5, "17-49"], ["h3\\\\MH3_cinematic_lora.safetensors", 0.2]], "adapter_blend": {"file": "pi_h3_2step_dwd_adapter_int8_convrot.safetensors", "mix": 1.0, "blocks": "40-49"}, "block_strength": {"40-49": 0.7}}',
}


class MiniMaxH3PiH3Recipe:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"recipe": (list(PIH3_RECIPES), {"default": "stock (adapter as shipped)",
                "tooltip": "Named pi-H3 adapter recipe. Use with pi-H3 4-step for the 2026-12-02 audio fix. Connect to the extender's pih3_adapter_json."})}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("pih3_adapter_json",)
    FUNCTION = "get"
    CATEGORY = "MiniMax H3"

    def get(self, recipe):
        return (PIH3_RECIPES[recipe],)


NODE_CLASS_MAPPINGS = {"MiniMaxH3PiH3Recipe": MiniMaxH3PiH3Recipe}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3PiH3Recipe": "MiniMax H3 pi-H3 Recipe"}
