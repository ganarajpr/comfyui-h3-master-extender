"""pi-H3 adapter recipes: named, tested values for the extender's pih3_adapter_json socket.
Connect "MiniMax H3 pi-H3 Recipe" -> pih3_adapter_json. Each recipe is a JSON string the engine already accepts
(see pdd_pure_engine.parse_pih3_adapter_json). Numbers are from ~/Projects/h3-model-eval (founder eval, 2026-12-02)."""
import json

PIH3_RECIPES = {
    "stock (adapter as shipped)": "",
    # Egyptian 720p: range 9.7 -> 32.2 dB, quiet floor -25.8 -> -51.2 dB, hiss -42.7 -> -47.5; kunoichi: edge width 5.07 -> 4.86 px,
    # detail 1.71 -> 2.95x Pika, final-cut contact kept. Known open issue: saturation 1.20 -> 1.43x Pika.
    # AUDIO-ONLY (2026-12-02 night, s4o_g14): picture = stock 4-step. Egyptian 720p: range 9.7 -> 42.9 dB (Pika+DMAD 40.2),
    # hiss -42.7 -> -61.1, quiet floor -63.9, loud -20.9 (Pika -14.9). Edits: base audio_out x1.4, channel scale fix, neuron cut
    # 46-49, audio gate+scale x0.8 in 40-49. Use with pi-H3 4-step on FL2VA.
    "4-step audio-only (s4o_g14, picture = stock)": '{"keep_base_audio_out": true, "audio_channel_mix": {"k": 512, "mix": -0.6, "parts": ["scale"]}, "audio_neuron_full": {"map": "lm0_egypt.json", "top": 0.1, "blocks": "46-49", "mix": 0}, "mod_edits": [{"modality": "audio", "blocks": "40-49", "parts": ["gate"], "mix": 1.0, "gain": 0.8}, {"modality": "audio", "blocks": "40-49", "parts": ["scale"], "mix": 1.0, "gain": 0.8}], "audio_out_gain": 1.4}',
    "4-step audio fix + cinematic (2026-12-02 best)": '{"keep_base_audio_out": true, "audio_channel_mix": {"k": 512, "mix": -0.6, "parts": ["scale"]}, "audio_mod_mix": {"blocks": "0-49", "mix": -0.3, "parts": ["gate", "scale", "shift"]}, "audio_neuron_full": {"map": "lm0_egypt.json", "top": 0.1, "blocks": "46-49", "mix": 0}, "pre_loras": [["h3\\\\minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors", 0.5, "17-49"], ["h3\\\\MH3_cinematic_lora.safetensors", 0.2]], "adapter_blend": {"file": "pi_h3_2step_dwd_adapter_int8_convrot.safetensors", "mix": 1.0, "blocks": "40-49"}, "block_strength": {"40-49": 0.7}}',
    # pi-H3 1.5 DWD 4-step AUDIO-ONLY (2026-12-03, d15a): audio neurons from 1.5's own probe of kunoichi (output/activation_probe/
    # p15_kun.json) -> base in the full-weight blocks 46-49 (top 0.2) and LoRA off in blocks 17-49 (top 0.05). 720p range: Egyptian
    # 13.2 -> 22.9 dB, kunoichi 7.0 -> 9.2, demon 8.0 -> 10.7 (Pika+DMAD 40.2 / 17.1 / 23.2); picture and chained grain unchanged.
    # Use with pih3_version "1.5 DWD", pi-H3 4-step. The 1.0 recipes above do NOT transfer to 1.5 (they flatten fights).
    "1.5 DWD 4-step audio-only (d15a)": '{"audio_neuron_full": {"map": "p15_kun.json", "top": 0.2, "ratio_min": 4.0, "blocks": "0-49", "mix": 0.0}, "audio_neuron_mask": {"map": "p15_kun.json", "top": 0.05, "ratio_min": 4.0, "blocks": "17-49", "factor": 0.0}}',
    # Stronger (d15a4m1): same neurons, full-weight edit pushed past base (mix -1). 720p range 32.1 / 12.9 / 14.5 dB (80/75/63% of
    # Pika); kunoichi saturation +5%, chained grain 1.14 (Pika 1.13). Loosening ratio_min below 4 gets more audio but the extra neurons
    # also drive colour (+16% saturation) - don't.
    "1.5 DWD 4-step audio (d15a4m1, stronger)": '{"audio_neuron_full": {"map": "p15_kun.json", "top": 0.2, "ratio_min": 4.0, "blocks": "0-49", "mix": -1.0}, "audio_neuron_mask": {"map": "p15_kun.json", "top": 0.05, "ratio_min": 4.0, "blocks": "17-49", "factor": 0.0}}',
    # d15a4m1 with the 25% most colour-moving neurons left unedited (colour_drop, PR #75). 720p music-N/A range kunoichi 22.3 /
    # demon 22.9 dB (82/84% of Pika); demon picture = bare on every axis, kunoichi sat +3.9% (was +7%).
    "1.5 DWD 4-step audio (d15a4m1 + colour drop 25%)": '{"audio_neuron_full": {"map": "p15_kun.json", "top": 0.2, "ratio_min": 4.0, "blocks": "0-49", "mix": -1.0, "colour_drop": {"dirs": "colour_dirs3.json", "frac": 0.25, "weight": "video"}}, "audio_neuron_mask": {"map": "p15_kun.json", "top": 0.05, "ratio_min": 4.0, "blocks": "17-49", "factor": 0.0}}',
    # AUDIO-POST (2026-12-04): the pi-H3 4-step pass makes the video; its finished frames are shrunk to 384x224 and re-encoded, then the
    # audio is sampled on the undistilled base at real CFG 4 (12 steps, denoise 1) against that frozen small video (KV cache, int4).
    # The video is carried bit-exact, only the audio stream is replaced. Needs ComfyUI-H3-AudioRefine. Not combinable with audio_first.
    "1.5 DWD 4-step · Audio-Post 384p CFG4 + balanced look (recommended)": '{"audio_post": {"width": 384, "height": 224, "steps": 12, "cfg": 4.0}, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}, "dwd_rgb_fold": {"contrast": 0.94, "lift": -0.012, "sat": 0.93}}',
    "1.5 DWD 4-step · Audio-Post 384p CFG4 + balanced look + prompt boost": '{"audio_post": {"width": 384, "height": 224, "steps": 12, "cfg": 4.0}, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}, "dwd_rgb_fold": {"contrast": 0.94, "lift": -0.012, "sat": 0.93}, "text_attn_boost": {"blocks": "0-20", "k_scale": 1.25, "v_scale": 1.0, "sigma_min": 0.85}}',
    # FAST variant: 320x192 + 8 steps. The 2-slot int4 KV cache shrinks to ~5.0-5.5 GB, so cache_backend auto fits it in VRAM next to the
    # ~20 GB DiT (6 GiB headroom kept on a 32 GB 5090): audio-post drops from ~22 s to ~13 s, a full 15 s 720p clip to ~95 s.
    # 384p/12 steps (above) stays the max-margin recommended preset.
    "1.5 DWD 4-step · Audio-Post 320p 8-step CFG4 + balanced look (fast)": '{"audio_post": {"width": 320, "height": 192, "steps": 8, "cfg": 4.0}, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}, "dwd_rgb_fold": {"contrast": 0.94, "lift": -0.012, "sat": 0.93}}',
    # AUDIO-FIRST (2026-12-04): the audio is sampled first on the undistilled base at real CFG 4 with a 128x64 video latent (12 steps,
    # same single Qwen load, no pictures), frozen into the pi-H3 4-step pass and carried into the result bit-exact. No audio weight edits.
    "1.5 DWD 4-step · Audio-First CFG4 + balanced look (recommended)": '{"audio_first": {"width": 128, "height": 64, "steps": 12, "cfg": 4.0}, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}, "dwd_rgb_fold": {"contrast": 0.94, "lift": -0.012, "sat": 0.93}}',
    "1.5 DWD 4-step · Audio-First CFG4 + balanced look + prompt boost": '{"audio_first": {"width": 128, "height": 64, "steps": 12, "cfg": 4.0}, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}, "dwd_rgb_fold": {"contrast": 0.94, "lift": -0.012, "sat": 0.93}, "text_attn_boost": {"blocks": "0-20", "k_scale": 1.25, "v_scale": 1.0, "sigma_min": 0.85}}',
    # Weight-only baseline for the audio-first A/B: the base audio_out layer + the same visual edits, no audio edits and no audio-first.
    "1.5 DWD 4-step · base audio_out + balanced look (weight-only, no static)": '{"keep_base_audio_out": true, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}, "dwd_rgb_fold": {"contrast": 0.94, "lift": -0.012, "sat": 0.93}}',
    # pi-H3 1.5 DWD 4-step TOKEN-GATED (2026-12-03, opt_v2_balanced, founder-approved): zero probe maps, zero audio->video leak.
    # Audio: audio_token_mlp b46-49 mix -0.40 + audio_final_adaln 0.35 + base audio_out. Visual: step-4 video_token_mlp b40-49
    # mix 0.50 (slashes 59-70% of excess edge ringing) + pre-clamp dwd_rgb_fold (contrast 0.94, lift -0.012, sat 0.93).
    # 720p eval: Egyptian range 38.3 dB / hiss -55.2 / 29/30w, kunoichi 27.8 dB (Pika 26.9), 30s demon 32.1 dB (c1 34.3 / c2 28.0);
    # OKLab C & L5 match Pika within 0.002. Use with pih3_version "1.5 DWD", pi-H3 4-step on FL2VA.
    "1.5 DWD 4-step clean audio + balanced look (opt_v2, recommended)": '{"keep_base_audio_out": true, "audio_token_mlp": {"blocks": "46-49", "mix": -0.4}, "audio_final_adaln": {"mix": 0.35, "parts": ["shift", "scale"]}, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}, "dwd_rgb_fold": {"contrast": 0.94, "lift": -0.012, "sat": 0.93}}',
    # Opt-in prompt-adherence variant (2026-12-04, opt_v2_prompt): opt_v2 + post-QK-norm text_attn_boost (blocks 0-20, k_scale 1.25,
    # sigma >= 0.85 = steps 1-2). Zero speed cost. 720p eval: Egyptian 30/30w, range 39.7 dB, hiss -57.5, ring -4%, cuts 0.282 -> 0.296;
    # kunoichi_fix13_na kills hallucinated speech (8w -> 1w), hiss -14.5; 30s demon cGrit 1.004 -> 0.959, c1/c2 range 32.8 / 27.4 dB.
    "1.5 DWD 4-step clean audio + balanced look + prompt boost (opt_v2_prompt)": '{"keep_base_audio_out": true, "audio_token_mlp": {"blocks": "46-49", "mix": -0.4}, "audio_final_adaln": {"mix": 0.35, "parts": ["shift", "scale"]}, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}, "dwd_rgb_fold": {"contrast": 0.94, "lift": -0.012, "sat": 0.93}, "text_attn_boost": {"blocks": "0-20", "k_scale": 1.25, "v_scale": 1.0, "sigma_min": 0.85}}',
    # Faster variant (opt_v3_crisp): opt_v2 with the step-4 video_token_mlp only in the full-weight blocks 46-49 (40-45 keep the
    # adapter as shipped). Kunoichi 15 s 720p: ~94 s vs opt_v2's ~100 s, scores nearly identical (2026-12-03). Not founder-judged yet.
    "1.5 DWD 4-step clean audio + balanced look, faster (opt_v3_crisp)": '{"keep_base_audio_out": true, "audio_token_mlp": {"blocks": "46-49", "mix": -0.4}, "audio_final_adaln": {"mix": 0.35, "parts": ["shift", "scale"]}, "video_token_mlp": {"blocks": "46-49", "mix": 0.5, "sigma_max": 0.7}, "dwd_rgb_fold": {"contrast": 0.94, "lift": -0.012, "sat": 0.93}}',
    # Runner-up (opt_v1_clean): pure token-gated trunk without RGB fold (keeps raw FL2VA teacher chroma & 30/30w Egyptian recall).
    "1.5 DWD 4-step clean audio + trunk only (opt_v1, no RGB fold)": '{"keep_base_audio_out": true, "audio_token_mlp": {"blocks": "46-49", "mix": -0.35}, "audio_final_adaln": {"mix": 0.45, "parts": ["shift", "scale"]}, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}}',
    # CHAINABLE opt_v1 (opt_v1_chain, 2026-12-08): opt_v1_clean made safe for multi-clip chains, verified on a 3-clip 43 s skin chain + fights +
    # 7-ref scenes at native 1280x720 on the hyb25 base (minimax_h3_hybrid_fl2va_ref2va_b25-49-int8). audio_token_mlp mix is 0.0 (OFF): the
    # negative mix (-0.35 / -0.4) oscillates into audio hiss on clip 3 of a chain; the final-adaln 0.45 and the base audio_out stay, so the
    # clip-3 audio is clean (-28 dB range). chain_overlap_stab is on (lut_hf + hf_max 0.35, 4-frame crossfade); it pairs with the
    # feedback-ref softening and the clean DWD context, and together with hyb25 keeps skin texture and identity clean over three clips.
    "1.5 DWD 4-step clean audio + chainable (opt_v1_chain)": '{"keep_base_audio_out": true, "context_source": "x0_prev", "split_b46_lora": true, "audio_token_mlp": {"blocks": "46-49", "mix": 0.0}, "audio_final_adaln": {"mix": 0.45, "parts": ["shift", "scale"]}, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}, "chain_overlap_stab": {"enabled": true, "lut_hf": true, "mode": "smooth_ycbcr", "hf_radius": 0.70, "hf_max": 0.0, "anchor_pull": 0.20, "xfade_frames": 4}}',
    # opt_v1_chain = the production winner of the 2026-12-12 6-clip still-life and 10-clip pottery-studio benchmarks: the chainable opt_v1 trunk
    # + context_source x0_prev (the next clip's motion context is the model's own step-(N-1) x0 latent, no pixel round trip) + split_b46_lora
    # (blocks 46-49 run base + the Kijai 1.5 LoRA on steps 1-3 and the full-rank DWD weights only on the last step; needs the matching
    # pi-H3 Kijai LoRA in the loras folder, otherwise it logs a warning and is skipped). It carries NO dwd_rgb_fold, so it stays neutral for the
    # hyb25 / standard bases. chain_overlap_stab uses the smooth zero-anchored YCbCr grade (mode smooth_ycbcr) with a weak pull
    # (anchor_pull 0.20) toward clip 1's stats.
    # opt_v1_chain_fold = opt_v1_chain + a zero-lift pre-clamp RGB fold (contrast / sat 0.96) for high-contrast / baked-RealismSlider
    # checkpoints (H3_NSFW_Best_int8, CleanB49) whose shadows / highlights collapse over long chains.
    "1.5 DWD 4-step clean audio + chainable NSFW / high-contrast (opt_v1_chain_fold)": '{"keep_base_audio_out": true, "context_source": "x0_prev", "split_b46_lora": true, "audio_token_mlp": {"blocks": "46-49", "mix": 0.0}, "audio_final_adaln": {"mix": 0.45, "parts": ["shift", "scale"]}, "video_token_mlp": {"blocks": "40-49", "mix": 0.5, "sigma_max": 0.7}, "dwd_rgb_fold": {"contrast": 0.96, "lift": 0.0, "sat": 0.96}, "chain_overlap_stab": {"enabled": true, "lut_hf": true, "mode": "smooth_ycbcr", "hf_radius": 0.70, "hf_max": 0.0, "anchor_pull": 0.20, "xfade_frames": 4}}',
    # ULTRAFRAME (pih3_version "UltraFrame DWD (Ref2VA)", Ref2VA base; audio shift 6 is automatic). v3 clean chain: PURE DWD_Ultraframe (no adapter
    # merge: merging pi-H3 1.5 / FL2VA into it, even 30 %, compounds into oil-painting sharpening and saturation drift over chained clips,
    # 10-arm ablation on 4- and 6-clip chains) + a gentle RGB fold (lift 0: a flat negative lift eats the dark blue channel hardest) + the text-attention boost. chain_overlap_stab lut_hf true +
    # hf_max 0.0 = LUT only (black-anchored, +-18-level clamp, scene-cut guarded tone / contrast / colour match, ZERO Gaussian blur) plus the
    # 4-frame boundary crossfade (which forces seam shift 0 and skips the legacy photometric fix, so the 2 conditioned overlap frames never
    # strobe at joins).
    # Stock keeps `chain_overlap_stab: true` = the legacy LUT + HF-blur stabilizer, for anyone who explicitly wants it.
    "UltraFrame \u00b7 stock (Ref2VA, overlap stab)": '{"chain_overlap_stab": true}',
    "UltraFrame \u00b7 v3 clean chain + polish (recommended)": '{"dwd_rgb_fold": {"contrast": 0.96, "lift": 0.0, "sat": 0.96}, "text_attn_boost": {"blocks": "0-20", "k_scale": 1.25, "v_scale": 1.0, "sigma_min": 0.85}, "audio_token_mlp": {"blocks": "46-49", "mix": -0.35}, "chain_overlap_stab": {"lut_hf": true, "hf_max": 0.0, "xfade_frames": 4}}',
    # + RealismSlider 1.2 merged into the base: removes the glossy / oily skin sheen on live-action portraits and dialogue.
    "UltraFrame \u00b7 v3 clean chain + RealismSlider (photoreal)": '{"dwd_rgb_fold": {"contrast": 0.96, "lift": 0.0, "sat": 0.96}, "text_attn_boost": {"blocks": "0-20", "k_scale": 1.25, "v_scale": 1.0, "sigma_min": 0.85}, "audio_token_mlp": {"blocks": "46-49", "mix": -0.35}, "pre_loras": [["h3\\\\MMH3-RealismSlider-V1.safetensors", 1.2]], "chain_overlap_stab": {"lut_hf": true, "hf_max": 0.0, "xfade_frames": 4}}',
    # Audio-Post replaces the audio anyway, so audio_token_mlp stays off here.
    "UltraFrame \u00b7 v3 clean chain + Audio-Post 320p 8-step CFG4": '{"dwd_rgb_fold": {"contrast": 0.96, "lift": 0.0, "sat": 0.96}, "text_attn_boost": {"blocks": "0-20", "k_scale": 1.25, "v_scale": 1.0, "sigma_min": 0.85}, "audio_post": {"width": 320, "height": 192, "steps": 8, "cfg": 4.0}, "chain_overlap_stab": {"lut_hf": true, "hf_max": 0.0, "xfade_frames": 4}}',
}


# Retired UltraFrame recipe names -> the recipe that replaced them (the 50/50 and 70/30 pi-H3 1.5 merges were superseded by the pure
# DWD_Ultraframe v3 clean chain). A saved workflow that still holds an old name runs the new recipe instead of failing validation.
_UF_NEW = {
    "polish (recommended)": "UltraFrame \u00b7 v3 clean chain + polish (recommended)",
    "RealismSlider (photoreal)": "UltraFrame \u00b7 v3 clean chain + RealismSlider (photoreal)",
    "Audio-Post 320p 8-step CFG4": "UltraFrame \u00b7 v3 clean chain + Audio-Post 320p 8-step CFG4",
}
PIH3_RECIPE_ALIASES = {
    f"UltraFrame \u00b7 {mix} pi-H3 1.5 + v2 {old}": new
    for mix in ("50/50", "70/30")
    for old, new in (("polish (recommended)", _UF_NEW["polish (recommended)"]),
                     ("polish + RealismSlider (photoreal)", _UF_NEW["RealismSlider (photoreal)"]),
                     ("polish + Audio-Post 320p 8-step CFG4", _UF_NEW["Audio-Post 320p 8-step CFG4"]))
}


def resolve_pih3_adapter_json(socket_value, recipe_name):
    """The pih3_adapter_json the engine runs: a non-empty wired socket wins, else the built-in recipe named in the pih3_recipe
    dropdown ('' for stock or an unknown / empty name, e.g. a workflow saved before the widget existed)."""
    if str(socket_value or "").strip():
        return socket_value
    name = str(recipe_name or "")
    return PIH3_RECIPES.get(PIH3_RECIPE_ALIASES.get(name, name), "")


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
