"""UltraFrame chain stabilizers (pure torch / numpy, no ComfyUI imports).

Closed-loop overlap stabilizer: clip i+1's DWD pixels drift from clip i's (colour, contrast, sharpness) and the drift compounds
along a chain. Before a clip's pixels are registered (so both the final video and the NEXT clip's context tail use them) they are
matched back to the previous clip's registered tail over the overlap window:

  * a smooth, black-anchored per-channel histogram-matching LUT (colour / contrast / exposure), then
  * a tight Gaussian high-frequency attenuation (blend toward a blurred copy) only when the clip is sharper than the reference,
    never below a sharpness floor taken from clip 1 (so sharpness cannot walk downward over a long chain).

Boundary crossfade helpers (`cosine_crossfade`, `boundary_offset_decay`) keep the frame count unchanged.
Frames are float tensors (T, H, W, 3) in [0, 1].
"""
import contextlib
import math
import threading

import numpy as np
import torch
import torch.nn.functional as F

SKIP_FRAMES = 4            # the first frames of a clip are the motion-context warm-up: never used for fitting
FLOOR_FACTOR = 0.92        # sharpness floor = 0.92 x mean lapV of clip 1's tail
LUT_SIGMA = 1.8
LUT_RADIUS = 5
DEFAULT_HF_RADIUS = 0.85
DEFAULT_HF_MAX = 0.35
DEFAULT_XFADE_FRAMES = 12
DEFAULT_DECAY_FRAMES = 36

_LAP = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])


CLEAN_GUARD = 2            # frames skipped after the overlap before the fit window starts
CLEAN_FIT_FRAMES = 16      # fit window length past the overlap (and the reference tail length)
CLEAN_MIN_BODY = 8         # a clip needs this many frames past the overlap to fit on its generated body


_LOCAL = threading.local()


@contextlib.contextmanager
def cpu_only():
    """Everything in this module run by THIS thread inside the block stays on the CPU (no CUDA context is created). Re-entrant; other
    threads, and so the ComfyUI Ref2VA path, are unaffected."""
    depth = getattr(_LOCAL, "cpu_depth", 0)
    _LOCAL.cpu_depth = depth + 1
    try:
        yield
    finally:
        _LOCAL.cpu_depth = depth


def _device():
    """CUDA when present (the 8-frame chunk passes run there), else CPU (unit tests, no GPU, or inside ``cpu_only()``)."""
    if getattr(_LOCAL, "cpu_depth", 0) > 0:
        return torch.device("cpu")
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _luma(frames):
    f = frames.float()
    return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]


def lap_variance(frames):
    """Mean over frames of the variance of the 3x3 Laplacian of the luma (a sharpness measure), on the 0-255 scale."""
    if frames.shape[0] == 0:
        return 0.0
    y = _luma(frames.to(_device())).unsqueeze(1) * 255.0
    lap = F.conv2d(y, _LAP.to(y.device).view(1, 1, 3, 3))
    return float(lap.flatten(1).var(dim=1, unbiased=False).mean().item())


def _gauss_kernel(radius, dtype=torch.float32, device="cpu"):
    """Odd 1D Gaussian kernel for a PIL-style GaussianBlur(radius): sigma = radius, support ceil(3 sigma) (min 1)."""
    sigma = max(float(radius), 1e-3)
    half = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-half, half + 1, dtype=dtype, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_blur_frames(frames, radius):
    """Separable Gaussian blur of (T, H, W, 3) frames (edge-replicated), pure torch conv2d."""
    k = _gauss_kernel(radius, device=frames.device)
    half = (k.numel() - 1) // 2
    x = frames.float().permute(0, 3, 1, 2)
    c = x.shape[1]
    x = F.pad(x, (half, half, 0, 0), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    x = F.pad(x, (0, 0, half, half), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return x.permute(0, 2, 3, 1)


def _histograms(frames):
    """(3, 256) float64 histograms of 8-bit-quantized frames, one row per channel."""
    q = (frames.to(_device()).float().clamp(0.0, 1.0) * 255.0).round().long()
    out = np.zeros((3, 256), dtype=np.float64)
    for c in range(3):
        out[c] = torch.bincount(q[..., c].reshape(-1), minlength=256).double().cpu().numpy()
    return out


MAX_LUT_DELTA = 18.0       # a LUT entry never moves more than this many levels from identity (real per-clip drift is ~5-12)
CUT_SEAM_MAD = 0.10        # (25.5 / 255; real continuous joins measure 0.013-0.046, cuts 0.15+) downsampled mean |prev last frame - first fit frame| above this = a different camera shot
CUT_LUMA_DIFF = 0.10       # |mean luma(fit window) - mean luma(reference)| above this = a lighting / shot jump (> 25 levels)


def fit_cdf_lut(sh, rh, max_delta=MAX_LUT_DELTA):
    """Smooth histogram-matching LUT (256 entries on the 0-255 scale) taking histogram `sh` to `rh`. ALWAYS anchored at 0 -> 0 and
    255 -> 255 (a reference without pure blacks must never lift the shadows, clip after clip), and clamped to +-`max_delta`
    around the identity so a moving subject or a different shot can never wash a clip out."""
    sh = np.asarray(sh, dtype=np.float64)
    rh = np.asarray(rh, dtype=np.float64)
    if sh.sum() <= 0 or rh.sum() <= 0:
        return np.arange(256, dtype=np.float64)
    scdf = (np.cumsum(sh) - 0.5 * sh) / sh.sum()
    rcdf = (np.cumsum(rh) - 0.5 * rh) / rh.sum()
    lut = np.interp(scdf, rcdf, np.arange(256, dtype=np.float64))
    ident = np.arange(256, dtype=np.float64)
    lut = np.clip(lut, ident - max_delta, ident + max_delta)
    lut[0], lut[255] = 0.0, 255.0
    xs = np.arange(-LUT_RADIUS, LUT_RADIUS + 1)
    ker = np.exp(-0.5 * (xs / LUT_SIGMA) ** 2)
    ker /= ker.sum()
    padded = np.pad(lut, LUT_RADIUS, mode="edge")
    lut = np.convolve(padded, ker, mode="valid")
    lut[0], lut[255] = 0.0, 255.0
    return np.maximum.accumulate(np.clip(lut, 0.0, 255.0))


def apply_luts_inplace(pixels, luts, chunk=8):
    """Apply per-channel LUTs ((3, 256) on the 0-255 scale, linearly interpolated) to (T, H, W, 3) frames, in place, in chunks."""
    dev = _device()
    lut_t = torch.as_tensor(np.asarray(luts), dtype=torch.float32, device=dev) / 255.0
    for s in range(0, pixels.shape[0], chunk):
        seg = pixels[s:s + chunk]
        x = seg.to(dev).float().clamp(0.0, 1.0) * 255.0
        lo = x.floor().clamp(0, 254)
        frac = x - lo
        lo = lo.long()
        out = torch.empty_like(x)
        for c in range(3):
            tab = lut_t[c]
            out[..., c] = tab[lo[..., c]] * (1.0 - frac[..., c]) + tab[lo[..., c] + 1] * frac[..., c]
        seg.copy_(out.clamp_(0.0, 1.0).to(device=seg.device, dtype=seg.dtype))
        del x, lo, frac, out


def _pick_indices(n, k=4):
    if n <= k:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def fit_hf_attenuation(col_ovl, target_lv, hf_radius=DEFAULT_HF_RADIUS, hf_max=DEFAULT_HF_MAX):
    """Blend weight a in [0, hf_max] toward a Gaussian-blurred copy so the probe's lapV lands on `target_lv`. 0 when the clip is
    not sharper than the target (within 3 %). The blur is computed ONCE; lapV of the blend falls monotonically with a, so a
    bisection (7 steps) finds the weight; if even hf_max stays sharper than the target, hf_max is returned."""
    dev = _device()
    probe = col_ovl[_pick_indices(col_ovl.shape[0])].float().to(dev)
    col_lv = lap_variance(probe)
    if hf_max <= 0.0 or col_lv <= target_lv * 1.03:
        return 0.0
    blur = gaussian_blur_frames(probe, hf_radius)

    def lv(a):
        return lap_variance(probe * (1.0 - a) + blur * a)

    if lv(hf_max) >= target_lv:
        return float(hf_max)
    lo, hi = 0.0, float(hf_max)            # lv(lo) > target > lv(hi)
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        if lv(mid) > target_lv:
            lo = mid
        else:
            hi = mid
    best = lo if abs(lv(lo) - target_lv) < abs(lv(hi) - target_lv) else hi
    return float(best)


def apply_hf_attenuation_inplace(pixels, a, hf_radius=DEFAULT_HF_RADIUS, chunk=8):
    if a <= 0.0:
        return
    for s in range(0, pixels.shape[0], chunk):
        seg = pixels[s:s + chunk]
        x = seg.to(_device()).float()
        seg.copy_((x * (1.0 - a) + gaussian_blur_frames(x, hf_radius) * a).clamp_(0.0, 1.0).to(device=seg.device, dtype=seg.dtype))
        del x


INTRA_CUT_MAD = 0.10       # consecutive-frame (stride-8) MAD above this inside a window = a camera cut


def _step_mads(frames):
    """Stride-8 mean |difference| between consecutive frames: list of len(frames) - 1 floats."""
    if frames.shape[0] < 2:
        return []
    d = frames[1:, ::8, ::8].float() - frames[:-1, ::8, ::8].float()
    return d.abs().flatten(1).mean(dim=1).tolist()


def _trim_before_first_cut(frames, cut_mad=INTRA_CUT_MAD):
    """frames up to (and including) the last frame before the first camera cut; all of them when there is no cut."""
    for j, m in enumerate(_step_mads(frames)):
        if m > cut_mad:
            return frames[:j + 1]
    return frames


def _trim_after_last_cut(frames, cut_mad=INTRA_CUT_MAD):
    """Only the frames AFTER the last camera cut; all of them when there is no cut."""
    mads = _step_mads(frames)
    for j in range(len(mads) - 1, -1, -1):
        if mads[j] > cut_mad:
            return frames[j + 1:]
    return frames


def _overlap_sensor_grade(pixels, prev_tail, overlap, info, anchor_stats=None, anchor_pull=0.0, anchor_max_luma_diff=0.12,
                          hf_cap=None):
    """Calibrate the generator's own boost from the conditioned overlap (pixels[4:overlap-guard] vs the same instants of the previous tail)
    and cancel it across the WHOLE clip with the smooth YCbCr grade. Used on scene cuts and chain-memory joins, where the body is a different
    shot from the tail and only the overlap is comparable. Always marks the join as a visual cut (`lut_skipped`)."""
    info["lut_skipped"] = True
    why = info.get("reason")

    def fail(msg):
        info["reason"] = f"{why}; {msg}" if why else msg
        return info

    guard = OVL_TAIL_GUARD if overlap - SKIP_FRAMES >= 6 else 0
    stop = overlap - guard
    if int(prev_tail.shape[0]) < overlap:
        return fail("overlap sensor: tail shorter than the overlap")
    src_ovl = pixels[SKIP_FRAMES:stop]
    ref_ovl = prev_tail[-overlap + SKIP_FRAMES:(-guard if guard else None)]
    if int(src_ovl.shape[0]) < 4 or tuple(src_ovl.shape) != tuple(ref_ovl.shape):
        return fail("overlap sensor: overlap too short")
    ovl_mad = float((src_ovl[:, ::8, ::8].float() - ref_ovl[:, ::8, ::8].float()).abs().mean().item())
    info["ovl_mad"] = ovl_mad
    if ovl_mad > OVL_MATCH_MAX_MAD:
        return fail(f"overlap sensor: overlap does not match the tail (mad={ovl_mad:.3f})")
    src_stats, ref_stats = compute_body_grade_stats(src_ovl), compute_body_grade_stats(ref_ovl)
    if src_stats is None or ref_stats is None:
        return fail("overlap sensor: no stats")
    ref_lv = lap_variance(ref_ovl)
    # The conditioned overlap is trimmed from the output: the kept clip is the new shot's body, where only BODY_PERSISTENCE of the measured
    # boost persists, uniformly (the zero-anchored chroma gain cannot tint neutrals).
    params = _apply_ycbcr_grade_inplace(pixels, src_stats, ref_stats, src_ovl, overlap=0, chroma_str=1.0, luma_str=1.0, ramp_frames=0,
                                        body_persistence=BODY_PERSISTENCE, ease_start=0, ease_frames=0)
    hf_a, pre_lv, post_lv = _apply_gated_hf_cap(pixels, pixels[SKIP_FRAMES:stop], ref_lv, hf_cap=hf_cap)
    info.update(applied=True, hf_a=hf_a, mode="overlap_sensor_ycbcr", ref_lap_v=ref_lv, pre_hf_lap_v=pre_lv, post_lap_v=post_lv, **params)
    if anchor_stats is not None and float(anchor_pull) > 0.0:
        _anchor_second_pass(pixels, overlap, anchor_stats, float(anchor_pull), float(anchor_max_luma_diff), info)
    return info


def _anchor_second_pass(pixels, overlap, anchor_stats, anchor_pull, max_luma_diff, info):
    """After the overlap sensor cancelled the hop's own gain: when the body is in the anchor's lighting regime but its contrast / chroma /
    shadows / highlights drifted from the clip-1 anchor, a gentle bounded pull (strength = anchor_pull) toward the anchor."""
    T = int(pixels.shape[0])
    body = pixels[overlap:] if T > overlap + 4 else pixels
    st = compute_body_grade_stats(body)
    if st is None or abs(st["ym"] - anchor_stats["ym"]) >= max_luma_diff:
        return False
    drift = any(_log_ratio(st, anchor_stats, k) > 0.06 for k in ("ys", "cb_rms", "cr_rms"))
    drift = drift or st.get("blk_frac", 0.0) > anchor_stats.get("blk_frac", 0.0) + 0.06 \
        or st.get("y_p95", 1.0) < anchor_stats.get("y_p95", 1.0) - 0.08
    if not drift:
        return False
    _apply_ycbcr_grade_inplace(pixels, st, anchor_stats, body, overlap=0, chroma_str=anchor_pull, luma_str=anchor_pull,
                               body_persistence=1.0, ease_start=0, ease_frames=0, max_gamma=_crush_max_gamma(st, anchor_stats))
    info["anchor_pulled"] = True
    return True


def _log_ratio(a, b, k):
    va, vb = float(a.get(k, 0.0)), float(b.get(k, 0.0))
    if va <= 1e-6 or vb <= 1e-6:
        return 0.0
    return abs(math.log(va / vb))


def _crush_max_gamma(src_stats, anchor_stats):
    """1.0 (never darken further) when `src` has more crushed blacks than the anchor and is already darker than it, else None."""
    if anchor_stats is not None and src_stats.get("blk_frac", 0.0) > anchor_stats.get("blk_frac", 0.0) + 0.06 \
            and src_stats["ym"] < anchor_stats["ym"]:
        return 1.0
    return None


def stabilize_dwd_overlap_frames(pixels, prev_tail, overlap, floor_lap_v=None, hf_radius=DEFAULT_HF_RADIUS,
                                 hf_max=DEFAULT_HF_MAX, force_overlap_sensor=False, mode=None, anchor_stats=None, anchor_pull=0.0,
                                 anchor_max_luma_diff=0.12):
    """Match `pixels` ((T, H, W, 3) in [0, 1], edited IN PLACE, all frames) to the previous clip's registered tail. The fit window
    is the first clean generated frames pixels[overlap + 2 : overlap + 18] vs prev_tail[-16:] (pixels[4:overlap] vs
    prev_tail[-(overlap - 4):] only for clips shorter than overlap + 8); the result is applied to ALL frames. Returns an info dict; `applied` is False (pixels
    untouched) when the inputs do not allow a fit (overlap < 8, short tail, mismatched size, non-finite data).

    hf_max > 0: the legacy CDF LUT + HF attenuation path (a cut is simply skipped). hf_max <= 0 (default): a smooth YCbCr grade with
    unity-gain cancellation on a continuous join (mode "smooth_ycbcr"); on a scene cut, an intra-window cut, a big lighting jump or with
    `force_overlap_sensor` (chain-memory joins) the grade is calibrated from the conditioned OVERLAP instead (mode "overlap_sensor_ycbcr",
    still reported as `lut_skipped` so the caller treats the join as a cut). `cut_reason` names why the body fit was not used.

    mode: None = legacy dispatch on hf_max (above); "smooth_ycbcr" forces the smooth path (an explicit hf_max > 0 then only caps the gated
    sharpness blur at min(hf_max, SMOOTH_HF_MAX)); "legacy_lut" forces the CDF LUT path. anchor_stats / anchor_pull: weak pull toward clip 1's
    stats (see blend_anchor_stats), smooth path only."""
    info = {"applied": False, "hf_a": 0.0, "reason": None}
    overlap = int(overlap)
    if mode not in (None, "smooth_ycbcr", "legacy_lut"):
        raise ValueError(f"unknown overlap stabilizer mode {mode!r}")
    smooth = float(hf_max) <= 0.0 if mode is None else mode == "smooth_ycbcr"
    hf_cap = min(float(hf_max), SMOOTH_HF_MAX) if float(hf_max) > 0.0 else SMOOTH_HF_MAX
    if not smooth and float(hf_max) <= 0.0:
        hf_max = DEFAULT_HF_MAX
    anchor_pull = float(anchor_pull or 0.0)
    sensor_kw = dict(anchor_stats=anchor_stats, anchor_pull=anchor_pull, anchor_max_luma_diff=float(anchor_max_luma_diff), hf_cap=hf_cap)
    if pixels is None or prev_tail is None or pixels.ndim != 4 or prev_tail.ndim != 4:
        info["reason"] = "no pixels / tail"
        return info
    T = int(pixels.shape[0])
    if overlap < 8:
        info["reason"] = "overlap < 8"
        return info
    if T < overlap:
        info["reason"] = "tail or clip shorter than the overlap"
        return info
    if tuple(prev_tail.shape[1:3]) != tuple(pixels.shape[1:3]):
        info["reason"] = "size mismatch"
        return info
    if smooth and force_overlap_sensor:
        info["cut_reason"] = "forced overlap sensor"
        return _overlap_sensor_grade(pixels, prev_tail, overlap, info, **sensor_kw)
    if T >= overlap + CLEAN_MIN_BODY:
        # Fit on the first CLEAN generated frames: the conditioned overlap (frames 0..overlap-1) comes out brighter and sharper than
        # the generated body, so fitting on it would darken / flatten everything after it, clip after clip.
        n_ref = min(int(prev_tail.shape[0]), CLEAN_FIT_FRAMES)
        if n_ref < SKIP_FRAMES:
            info["reason"] = "tail shorter than the overlap"
            return info
        src = pixels[overlap + CLEAN_GUARD:min(T, overlap + CLEAN_FIT_FRAMES + CLEAN_GUARD)]
        ref = prev_tail[-n_ref:]
        info["window"] = "body"
    else:
        # tiny clips only: no generated body to fit on, fall back to the overlap itself
        n = overlap - SKIP_FRAMES
        if int(prev_tail.shape[0]) < n:
            info["reason"] = "tail or clip shorter than the overlap"
            return info
        src = pixels[SKIP_FRAMES:overlap]
        ref = prev_tail[-n:]
        info["window"] = "overlap"
    if not (torch.isfinite(src).all() and torch.isfinite(ref).all()):
        info["reason"] = "non-finite"
        return info

    def cut(reason):
        """A cut: the legacy path skips the clip; the smooth path calibrates from the overlap instead."""
        info["reason"] = reason
        info["cut_reason"] = reason
        info["lut_skipped"] = True
        return _overlap_sensor_grade(pixels, prev_tail, overlap, info, **sensor_kw) if smooth else info

    if info.get("window") == "body":
        # Scene-cut guards: a hard cut to another shot at the join, a cut INSIDE the fit window, a late cut in the reference tail, or a
        # big lighting jump is not drift. Matching it would drag the new shot's histogram onto the old one (or poison the LUT with two
        # shots), so the body is never fitted across it.
        last = prev_tail[-1, ::8, ::8].float()
        seam_mad = max(float((last - pixels[overlap, ::8, ::8].float()).abs().mean().item()),
                       float((last - src[0, ::8, ::8].float()).abs().mean().item()))
        info["seam_mad"] = seam_mad
        if seam_mad > CUT_SEAM_MAD:
            return cut(f"scene cut (mad={seam_mad:.3f})")
        ref = _trim_after_last_cut(ref)
        src = _trim_before_first_cut(src)
        if int(src.shape[0]) < 3 or int(ref.shape[0]) < 3:
            return cut("scene cut (intra-window cut)")
        luma_diff = abs(float(_luma(src).mean().item()) - float(_luma(ref).mean().item()))
        info["luma_diff"] = luma_diff
        if luma_diff > CUT_LUMA_DIFF:
            return cut(f"scene cut (mad={seam_mad:.3f}, dluma={luma_diff:.3f})")
    if smooth:
        # Default (v3 clean chain): a SMOOTH YCbCr grade, no blur, FULL unity-gain cancellation (the generator re-injects its boost every
        # hop, so anything left over compounds along the chain). Three independent non-linear 256-bin RGB curves (fit_cdf_lut) can warp
        # skin tones into patchy blotches; a gamma + contrast + chroma affine cannot.
        src_stats, ref_stats = compute_body_grade_stats(src), compute_body_grade_stats(ref)
        if src_stats is None or ref_stats is None:
            info["reason"] = "no stats"
            return info
        if int(prev_tail.shape[0]) >= overlap and overlap - SKIP_FRAMES >= 6:
            # diagnostics only (read before the pixels change): does the conditioned overlap show the same grade offset as the body?
            guard = OVL_TAIL_GUARD
            o_src = pixels[SKIP_FRAMES:overlap - guard]
            o_ref = prev_tail[-overlap + SKIP_FRAMES:-guard]
            if int(o_src.shape[0]) >= 4 and tuple(o_src.shape) == tuple(o_ref.shape):
                o_stats = compute_body_grade_stats(o_src)
                info["ovl_mad"] = float((o_src[:, ::8, ::8].float() - o_ref[:, ::8, ::8].float()).abs().mean().item())
                if o_stats is not None:
                    info["ovl_ym"], info["ovl_ys"] = o_stats["ym"], o_stats["ys"]
        info["body_ym"], info["body_ys"] = src_stats["ym"], src_stats["ys"]
        ref_lv = lap_variance(ref)
        body_win = info.get("window") == "body"
        if anchor_stats is not None and anchor_pull > 0.0:
            blended = blend_anchor_stats(ref_stats, anchor_stats, pull=anchor_pull, max_luma_diff=float(anchor_max_luma_diff))
            info["anchor_blended"] = blended != ref_stats
            ref_stats = blended
        # Full unity cancellation where it was measured (the fit window), relaxing over SEAM_EASE_FRAMES to the BODY_PERSISTENCE share that
        # still holds at the clip's end. Tiny clips (overlap window) keep the plain full correction.
        params = _apply_ycbcr_grade_inplace(pixels, src_stats, ref_stats, src, overlap=0, chroma_str=1.0, luma_str=1.0, ramp_frames=0,
                                            body_persistence=BODY_PERSISTENCE if body_win else 1.0,
                                            ease_start=overlap + CLEAN_GUARD + CLEAN_FIT_FRAMES if body_win else 0,
                                            ease_frames=SEAM_EASE_FRAMES if body_win else 0,
                                            max_gamma=_crush_max_gamma(src_stats, anchor_stats))
        info.update(applied=True, hf_a=0.0, mode="smooth_ycbcr", lut_skipped=False, ref_lap_v=ref_lv, **params)
        if body_win:
            hf_a, pre_lv, post_lv = _apply_gated_hf_cap(pixels, pixels[overlap + CLEAN_GUARD:min(T, overlap + CLEAN_FIT_FRAMES + CLEAN_GUARD)], ref_lv, hf_cap=hf_cap)
            info.update(hf_a=hf_a, pre_hf_lap_v=pre_lv, post_lap_v=post_lv)
        return info
    sh, rh = _histograms(src), _histograms(ref)
    luts = np.stack([fit_cdf_lut(sh[c], rh[c]) for c in range(3)])
    info["lut"] = luts
    # Colour first on the overlap probe, then the sharpness fit against what the colour step leaves.
    col = src.clone()
    apply_luts_inplace(col, luts)
    ref_lv = lap_variance(ref)
    target_lv = max(ref_lv, float(floor_lap_v or 0.0))
    info.update(ref_lap_v=ref_lv, target_lap_v=target_lv, src_lap_v=lap_variance(src))
    a = fit_hf_attenuation(col, target_lv, hf_radius, hf_max)
    del col
    apply_luts_inplace(pixels, luts)
    apply_hf_attenuation_inplace(pixels, a, hf_radius)
    info.update(applied=True, hf_a=a)
    return info


def soften_feedback_ref(img, radius=0.6, alpha=0.25, chroma_radius=0.0, chroma_alpha=0.0):
    """A softened COPY of a continuity picture ((T, H, W, 3) or (H, W, 3), float in [0, 1]) for use as a feedback reference:
    (1 - alpha) * x + alpha * gaussian_blur(x, radius). DWD-sharpened frames fed back as reference pictures amplify high-frequency carving
    clip after clip; a gentle softening breaks the loop. With chroma_radius > 0 and chroma_alpha > 0 a second step blurs ONLY Cb / Cr
    (luma stays sharp) to dissolve chroma blotches. The input is never modified; shape, dtype and device are preserved."""
    if img is None or (float(alpha) <= 0.0 and not (float(chroma_alpha) > 0.0 and float(chroma_radius) > 0.0)):
        return img
    x = img.unsqueeze(0) if img.ndim == 3 else img
    xf = x.float()
    out = xf
    if float(alpha) > 0.0:
        out = ((1.0 - float(alpha)) * xf + float(alpha) * gaussian_blur_frames(xf.to(_device()), radius).to(xf.device)).clamp_(0.0, 1.0)
    if float(chroma_alpha) > 0.0 and float(chroma_radius) > 0.0:
        out = _chroma_soften(out.to(_device()), float(chroma_radius), float(chroma_alpha)).to(xf.device)
    out = out.to(dtype=img.dtype, device=img.device)
    return out.squeeze(0) if img.ndim == 3 else out


def _chroma_soften(x, radius, alpha):
    """Blend Cb / Cr of (T, H, W, 3) toward their Gaussian blur; Y untouched."""
    y, cb, cr = _rgb_to_ycbcr(x)
    k = _gauss_kernel(radius, device=x.device)
    pad = int(k.numel() // 2)

    def blur(c):
        c4 = c.unsqueeze(1)
        c4 = torch.nn.functional.pad(c4, (pad, pad, pad, pad), mode="replicate")
        c4 = torch.nn.functional.conv2d(c4, k.view(1, 1, 1, -1))
        c4 = torch.nn.functional.conv2d(c4, k.view(1, 1, -1, 1))
        return c4.squeeze(1)

    cb2 = (1.0 - alpha) * cb + alpha * blur(cb)
    cr2 = (1.0 - alpha) * cr + alpha * blur(cr)
    return _ycbcr_to_rgb(y, cb2, cr2).clamp_(0.0, 1.0)


BODY_GRADE_MAX_LUMA_DIFF = 0.15   # |mean luma(clip) - mean luma(previous clip)| at or above this = a real lighting / location change: left alone


def _rgb_to_ycbcr(rgb):
    """BT.601 full-range YCbCr of (..., 3) RGB in [0, 1]: (y, cb, cr), each (...), cb / cr centred on 0."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.2990 * r + 0.5870 * g + 0.1140 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5000 * b
    cr = 0.5000 * r - 0.418688 * g - 0.081312 * b
    return y, cb, cr


def _ycbcr_to_rgb(y, cb, cr):
    r = y + 1.4020 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.7720 * cb
    return torch.stack((r, g, b), dim=-1)


def compute_body_grade_stats(frames, max_samples=16):
    """Luma and chroma statistics of a clip's body: up to `max_samples` evenly spaced frames of (T, H, W, 3) in [0, 1]. Chroma stats use
    the non-black pixels (y > 0.03; all pixels when fewer than 100 qualify) so deep shadows do not dilute them. Returns plain floats
    {"ym", "ys", "cbm", "cbs", "crm", "crs", "cb_rms", "cr_rms", "blk_frac", "y_p95", "b_p99"} or None for empty / non-finite / malformed
    input. blk_frac = share of crushed-black pixels (y < 5/255), y_p95 / b_p99 = highlight percentiles of luma / the blue channel."""
    if frames is None or frames.ndim != 4 or frames.shape[-1] != 3 or int(frames.shape[0]) <= 0:
        return None
    sample = frames[_pick_indices(int(frames.shape[0]), int(max_samples))].to(_device()).float().clamp(0.0, 1.0)
    if not bool(torch.isfinite(sample).all()):
        return None
    y, cb, cr = _rgb_to_ycbcr(sample)
    mask = y > 0.03
    if int(mask.sum()) < 100:
        mask = torch.ones_like(mask)
    cbv, crv = cb[mask], cr[mask]
    stride = max(1, int(y.numel()) // 2_000_000)           # torch.quantile has an input-size limit: subsample evenly
    y_flat, b_flat = y.reshape(-1)[::stride], sample[..., 2].reshape(-1)[::stride]
    return {"ym": float(y.mean()), "ys": float(y.std(unbiased=False)),
            "blk_frac": float((y < 5.0 / 255.0).float().mean()),
            "y_p95": float(torch.quantile(y_flat, 0.95)), "b_p99": float(torch.quantile(b_flat, 0.99)),
            "cbm": float(cbv.mean()), "cbs": float(cbv.std(unbiased=False)),
            "crm": float(crv.mean()), "crs": float(crv.std(unbiased=False)),
            "cb_rms": float((cbv * cbv).mean().sqrt()), "cr_rms": float((crv * crv).mean().sqrt())}


_ANCHOR_LOG_KEYS = ("ys", "cb_rms", "cr_rms", "cbs", "crs")
_ANCHOR_LIN_KEYS = ("cbm", "crm", "blk_frac", "y_p95", "b_p99")


def blend_anchor_stats(ref_stats, anchor_stats, pull=0.20, max_luma_diff=0.12):
    """Pull the previous clip's stats `ref_stats` weakly toward the clip-1 `anchor_stats` so the chain cannot random-walk away from clip 1.
    Unchanged copy when there is no anchor, pull <= 0 or the mean luma differs by max_luma_diff or more (an intentional dark <-> bright
    lighting change is kept). A shadow-crushed / highlight-collapsed `ref_stats` doubles the pull (capped at 0.45) so one collapsed clip
    cannot trap the clips after it. `ym` and the chroma means blend linearly, positive scale stats in log space."""
    out = dict(ref_stats)
    if anchor_stats is None or float(pull) <= 0.0 or abs(ref_stats["ym"] - anchor_stats["ym"]) >= float(max_luma_diff):
        return out
    p = float(pull)
    if ref_stats.get("blk_frac", 0.0) > anchor_stats.get("blk_frac", 0.0) + 0.06 \
            or ref_stats.get("y_p95", 1.0) < anchor_stats.get("y_p95", 1.0) - 0.08:
        p = max(p, min(0.45, p * 2.0))
    out["ym"] = (1.0 - p) * ref_stats["ym"] + p * anchor_stats["ym"]
    for k in _ANCHOR_LIN_KEYS:
        if k in ref_stats and k in anchor_stats:
            out[k] = (1.0 - p) * ref_stats[k] + p * anchor_stats[k]
    for k in _ANCHOR_LOG_KEYS:
        if k in ref_stats and k in anchor_stats:
            r, a = float(ref_stats[k]), float(anchor_stats[k])
            out[k] = r ** (1.0 - p) * a ** p if r > 0.0 and a > 0.0 else (1.0 - p) * r + p * a
    return out


def maybe_update_anchor(anchor_stats, clip_stats, lighting_jump=BODY_GRADE_MAX_LUMA_DIFF):
    """The anchor follows a deliberate lighting change (|dluma| >= lighting_jump) so the next scene is not dragged back, but never
    re-anchors onto a crushed / collapsed clip (more crushed blacks than the anchor, or y_p95 < 0.45)."""
    if anchor_stats is None:
        return clip_stats
    if clip_stats is None:
        return anchor_stats
    if abs(clip_stats["ym"] - anchor_stats["ym"]) >= float(lighting_jump):
        if clip_stats.get("blk_frac", 0.0) <= anchor_stats.get("blk_frac", 0.0) + 0.08 and clip_stats.get("y_p95", 1.0) >= 0.45:
            return clip_stats
    return anchor_stats


def _clampf(x, lo, hi):
    return max(lo, min(hi, float(x)))


# Wide enough that ONE hop of the generator's own boost (CleanB49 / PRISM + DWD_Ultraframe inject about +14 % contrast, +25-30 % Cb std,
# +14 % Cr std and a warm shift on every clip) is cancelled completely instead of saturating a clamp and leaking the remainder into the chain.
GRADE_CHROMA_GAIN_LO, GRADE_CHROMA_GAIN_HI = 0.65, 1.35
GRADE_CHROMA_SHIFT_MAX = 0.08                              # chroma offset (Cb / Cr units)
GRADE_GAMMA_LO, GRADE_GAMMA_HI = 0.78, 1.28
GRADE_CONTRAST_LO, GRADE_CONTRAST_HI = 0.75, 1.28

# Overlap sensor: the first `overlap` frames of a clip are CONDITIONED on the previous clip's tail, so they show the generator's boost on
# content that must equal the tail: a calibration of the clip's own gain that holds across scene cuts (the body there is a different shot).
OVL_MATCH_MAX_MAD = 0.18   # stride-8 MAD between the clip's overlap and the previous tail above this = the conditioning did not hold: no calibration
OVL_TAIL_GUARD = 2         # skip the last overlap frames before the cut: the transition bleeds into them


GRADE_CHROMA_RMS_MIN = 0.008   # a near-grayscale channel (RMS below this on either side) keeps gain 1.0: grayscale noise is never amplified
BODY_PERSISTENCE = 0.72        # share (log-space) of the seam-measured correction that still holds at the clip's end: ~28 % of the jump measured
                               # at the seam is a keyframe transient that decays over ~48 frames, ~72 % persists (measured on 3 checkpoints)
SEAM_EASE_FRAMES = 48

# Gated, sub-pixel sharpness cap: nothing at all unless the first generated frames came out clearly sharper than the previous clip's tail.
SMOOTH_HF_TRIGGER_RATIO = 1.15
SMOOTH_HF_TARGET_RATIO = 1.05
SMOOTH_HF_RADIUS = 0.70
SMOOTH_HF_MAX = 0.25


def _apply_ycbcr_grade_inplace(pixels, src, ref, probe, overlap=0, chroma_str=0.80, luma_str=0.45, ramp_frames=0, chunk=8,
                               body_persistence=1.0, ease_start=0, ease_frames=0, max_gamma=None):
    """Shared core of the smooth, black / white anchored YCbCr grade (body matcher AND the LUT-free seam match). `src` / `ref` are
    compute_body_grade_stats dicts of what is being fixed and what it should look like; `probe` = the frames `src` came from (for the
    post-gamma contrast statistics).

    Chroma is a pure ZERO-ANCHORED multiplicative gain (ratio of the chroma RMS values, clamped; grayscale channels keep 1.0): cb = 0 stays
    exactly 0, so neutral whites / greys / shadows are never tinted. `chroma_str` is applied in log space (gain ** chroma_str). Luma gets a
    gamma and contrast pull. Everything is tapered to zero at pure black / white.
    ramp_frames > 0: weight 0 before `overlap`, easing to 1 over ramp_frames frames after it.
    body_persistence < 1: the correction of frame t is raised to a power p(t): 1 up to `ease_start`, easing (half cosine) to body_persistence
    over `ease_frames` frames, then constant (ease_frames 0: constant body_persistence everywhere). The seam correction then relaxes toward
    the share that persists to the end of the clip instead of over-correcting it. max_gamma: upper bound for the luma gamma (1.0 = never
    darken further: the shadow-crush guard). Returns the parameters."""
    def rms(d, k):
        if k in d:
            return float(d[k])
        m, sd = (d["cbm"], d["cbs"]) if k == "cb_rms" else (d["crm"], d["crs"])
        return math.hypot(m, sd)

    def gain(k):
        sr, rr = rms(src, k), rms(ref, k)
        if sr < GRADE_CHROMA_RMS_MIN or rr < GRADE_CHROMA_RMS_MIN:
            return 1.0
        return _clampf(rr / sr, GRADE_CHROMA_GAIN_LO, GRADE_CHROMA_GAIN_HI)

    cb_gain = gain("cb_rms") ** float(chroma_str)
    cr_gain = gain("cr_rms") ** float(chroma_str)
    ym_t = src["ym"] + luma_str * (ref["ym"] - src["ym"])
    ys_t = src["ys"] + luma_str * (ref["ys"] - src["ys"])
    gamma = _clampf(math.log(_clampf(ym_t, 0.05, 0.95)) / math.log(_clampf(src["ym"], 0.05, 0.95)), GRADE_GAMMA_LO, GRADE_GAMMA_HI)
    if max_gamma is not None:
        gamma = min(gamma, float(max_gamma))
    dev = _device()
    pr = probe[_pick_indices(int(probe.shape[0]), 16)].to(dev).float().clamp(0.0, 1.0)
    yp = _rgb_to_ycbcr(pr)[0]
    del pr

    def y1_stats(g):
        y1p = torch.where(yp > 0, yp.clamp(1e-4, 1.0).pow(g), yp)
        return float(y1p.mean()), float(y1p.std(unbiased=False))

    y1_mean, y1_std = y1_stats(gamma)
    c_gain = _clampf(ys_t / max(y1_std, 1e-4), GRADE_CONTRAST_LO, GRADE_CONTRAST_HI)

    T = int(pixels.shape[0])
    ramp = int(ramp_frames)
    overlap = int(overlap)
    bp = float(body_persistence)
    ease_start, ease_frames = int(ease_start), int(ease_frames)

    def weight(t):
        if ramp <= 0:
            return 1.0
        if t < overlap:
            return 0.0
        if t < overlap + ramp:
            return 0.5 - 0.5 * math.cos(math.pi * (t - overlap) / ramp)
        return 1.0

    def persistence(t):
        if ease_frames <= 0 or bp >= 1.0:
            return bp
        if t <= ease_start:
            return 1.0
        if t < ease_start + ease_frames:
            return 1.0 + (bp - 1.0) * (0.5 - 0.5 * math.cos(math.pi * (t - ease_start) / ease_frames))
        return bp

    mean_cache = {}

    def y1_mean_for(g):
        key = round(g, 5)
        if key not in mean_cache:
            mean_cache[key] = y1_mean if abs(g - gamma) < 1e-9 else y1_stats(g)[0]
        return mean_cache[key]

    for s0 in range(0, T, int(chunk)):
        e0 = min(T, s0 + int(chunk))
        ts = range(s0, e0)
        ws = [weight(t) for t in ts]
        if not any(w > 0.0 for w in ws):
            continue
        ps = [persistence(t) for t in ts]
        w = torch.tensor(ws, dtype=torch.float32, device=dev).view(-1, 1, 1)
        gam_t = torch.tensor([gamma ** p for p in ps], dtype=torch.float32, device=dev).view(-1, 1, 1)
        cg_t = torch.tensor([c_gain ** p for p in ps], dtype=torch.float32, device=dev).view(-1, 1, 1)
        cbg_t = torch.tensor([cb_gain ** p for p in ps], dtype=torch.float32, device=dev).view(-1, 1, 1)
        crg_t = torch.tensor([cr_gain ** p for p in ps], dtype=torch.float32, device=dev).view(-1, 1, 1)
        ym_t_frames = torch.tensor([y1_mean_for(gamma ** p) for p in ps], dtype=torch.float32, device=dev).view(-1, 1, 1)
        x = pixels[s0:e0].to(dev).float().clamp(0.0, 1.0)
        y, cb, cr = _rgb_to_ycbcr(x)
        y1 = torch.where(y > 0, y.clamp(1e-4, 1.0).pow(gam_t), y)          # exact 0 stays exactly 0
        taper = (y1 / 0.06).clamp(0.0, 1.0) * ((1.0 - y1) / 0.06).clamp(0.0, 1.0)
        y_target = (y1 + (y1 - ym_t_frames) * (cg_t - 1.0) * taper).clamp(0.0, 1.0)
        y_out = (y + w * (y_target - y)).clamp(0.0, 1.0)
        cb_out = cb + w * (cb * (cbg_t - 1.0)) * taper                     # multiplicative: cb == 0 stays exactly 0
        cr_out = cr + w * (cr * (crg_t - 1.0)) * taper
        out = _ycbcr_to_rgb(y_out, cb_out, cr_out).clamp_(0.0, 1.0)
        for i, wi in enumerate(ws):
            if wi > 0.0:                      # frames with weight 0 are never written back (bit-identical, no colour-space round trip)
                pixels[s0 + i] = out[i].to(device=pixels.device, dtype=pixels.dtype)
        del x, y, cb, cr, y1, taper, y_target, y_out, cb_out, cr_out, out
    return {"gamma": gamma, "c_gain": c_gain, "cb_gain": cb_gain, "cr_gain": cr_gain, "cb_shift": 0.0, "cr_shift": 0.0,
            "body_persistence": bp}


def _apply_gated_hf_cap(pixels, probe_slice, ref_lv, hf_cap=None):
    """Sub-pixel sharpness cap, only when the probe frames (a view into `pixels`) are clearly sharper than the reference: lapV above
    SMOOTH_HF_TRIGGER_RATIO x ref is pulled toward SMOOTH_HF_TARGET_RATIO x ref (never below ref) with a tight 0.70 px blur blend of at most
    SMOOTH_HF_MAX, applied to ALL frames. Returns (hf_a, lapV before, lapV after)."""
    post_lv = lap_variance(probe_slice)
    if ref_lv > 1e-3 and post_lv > ref_lv * SMOOTH_HF_TRIGGER_RATIO:
        hf_a = fit_hf_attenuation(probe_slice, ref_lv * SMOOTH_HF_TARGET_RATIO, hf_radius=SMOOTH_HF_RADIUS, hf_max=SMOOTH_HF_MAX if hf_cap is None else float(hf_cap))
        if hf_a > 0.0:
            apply_hf_attenuation_inplace(pixels, hf_a, hf_radius=SMOOTH_HF_RADIUS)
            return float(hf_a), post_lv, lap_variance(probe_slice)
    return 0.0, post_lv, post_lv


def match_body_grade_inplace(pixels, ref_stats, overlap=0, chroma_str=0.80, luma_str=0.45, max_luma_diff=BODY_GRADE_MAX_LUMA_DIFF,
                             ramp_frames=0, chunk=8):
    """Pairwise tone / chroma match of a clip's body to the PREVIOUS clip's body stats (no anchor to clip 1: a film that changes lighting on
    purpose keeps it). IN PLACE on `pixels` ((T, H, W, 3) in [0, 1]) in YCbCr (see _apply_ycbcr_grade_inplace; GRADE_* clamps). When the mean
    luma differs by max_luma_diff or more it is a lighting change and nothing is touched. With ramp_frames > 0 the correction fades in from
    0 at frame `overlap` to full over ramp_frames frames (frames before `overlap` are never touched); 0 = full strength everywhere."""
    overlap = int(overlap)
    body = pixels[overlap:] if int(pixels.shape[0]) > overlap + 4 else pixels
    src = compute_body_grade_stats(body)
    if src is None or ref_stats is None:
        return {"applied": False, "reason": "no stats"}
    dluma = abs(src["ym"] - ref_stats["ym"])
    if dluma >= float(max_luma_diff):
        return {"applied": False, "reason": f"lighting change (dluma={dluma:.3f})", "dluma": dluma}
    params = _apply_ycbcr_grade_inplace(pixels, src, ref_stats, body, overlap=overlap, chroma_str=chroma_str, luma_str=luma_str,
                                        ramp_frames=ramp_frames, chunk=chunk)
    return {"applied": True, "dluma": dluma, **params}


def tail_floor_lap_v(tail_frames, factor=FLOOR_FACTOR):
    """Sharpness floor recorded from clip 1's tail: 0.92 x its mean Laplacian variance."""
    return float(factor) * lap_variance(tail_frames)


def cosine_weights(n):
    """n weights easing 0 -> 1 on a half cosine, strictly inside (0, 1) at the ends (so the first / last frames still mix)."""
    return [0.5 - 0.5 * math.cos(math.pi * (i + 1) / (n + 1)) for i in range(int(n))]


def cosine_crossfade(a, b):
    """Blend two aligned windows of equal length ((n, H, W, 3)): frame i = (1 - w_i) a_i + w_i b_i, w a half cosine 0 -> 1. The
    output has exactly n frames, so swapping a window for its crossfade never changes a clip's frame count."""
    if a.shape != b.shape:
        raise ValueError(f"cosine_crossfade: windows differ {tuple(a.shape)} vs {tuple(b.shape)}")
    w = torch.tensor(cosine_weights(a.shape[0]), dtype=torch.float32, device=a.device).view(-1, 1, 1, 1)
    return (a.float() * (1.0 - w) + b.float() * w).clamp_(0.0, 1.0).to(a.dtype)


def boundary_offset_decay(previous_last, current, hold_frames=DEFAULT_XFADE_FRAMES, decay_frames=DEFAULT_DECAY_FRAMES,
                          probe_frames=4, max_offset=0.06):
    """Smooth the exposure / colour step at a clip boundary, IN PLACE on `current` ((T, H, W, 3)); the frame count is unchanged.
    The per-channel mean difference between the previous clip's last `probe_frames` frames and `current`'s first ones is applied in
    full for `hold_frames` frames, then decays to 0 over `decay_frames` frames on a half cosine (the previous clip is already
    written, so only the new frames move). The offset is tapered toward pure black and pure white (zero at 0.0 and 1.0, full from
    0.08 in) so shadows never lift into grey fog and highlights never clip flat. A scene cut at the boundary (stride-8 MAD above
    CUT_SEAM_MAD) is left alone. `previous_last` is (>= 1, H, W, 3). Returns the applied offset (3,) or None."""
    if previous_last is None or current is None or current.shape[0] == 0 or previous_last.shape[0] == 0:
        return None
    seam_mad = float((previous_last[-1, ::8, ::8].float() - current[0, ::8, ::8].float()).abs().mean().item())
    if seam_mad > CUT_SEAM_MAD:
        return None
    k = min(int(probe_frames), previous_last.shape[0], current.shape[0])
    off = (previous_last[-k:].float().mean(dim=(0, 1, 2)) - current[:k].float().mean(dim=(0, 1, 2))).clamp(-max_offset, max_offset)
    hold = max(0, int(hold_frames))
    decay = max(0, int(decay_frames))
    total = min(current.shape[0], hold + decay)
    for i in range(total):
        w = 1.0 if i < hold else 0.5 + 0.5 * math.cos(math.pi * (i - hold + 1) / (decay + 1))
        f = current[i].float()
        taper = (f / 0.08).clamp(0.0, 1.0) * ((1.0 - f) / 0.08).clamp(0.0, 1.0)
        current[i] = (f + off * (w * taper)).clamp_(0.0, 1.0).to(current.dtype)
    return off


def seam_hf_ease_inplace(previous_last, current, ease_frames=12, hf_radius=DEFAULT_HF_RADIUS, max_a=0.25):
    """Ease the sharpness pop across a continuous DWD join, IN PLACE on `current`: when the new clip's first 4 frames are noticeably
    sharper than the previous clip's last 4 (lapV > 1.12x), blend frame i of the first `ease_frames` frames toward its Gaussian blur
    with weight a0 * w_i, w a half cosine from 1 at frame 0 to 0 at frame `ease_frames`. Every later frame is untouched. Skipped at a
    scene cut (stride-8 MAD above CUT_SEAM_MAD). Returns a0 (0.0 when nothing was done)."""
    if previous_last is None or current is None or current.shape[0] < 4 or previous_last.shape[0] < 2:
        return 0.0
    if float((previous_last[-1, ::8, ::8].float() - current[0, ::8, ::8].float()).abs().mean().item()) > CUT_SEAM_MAD:
        return 0.0
    ref_lv = lap_variance(previous_last[-4:])
    src_lv = lap_variance(current[:4])
    if not (ref_lv > 1.0 and src_lv > ref_lv * 1.12):
        return 0.0
    a0 = fit_hf_attenuation(current[:4], ref_lv, hf_radius, max_a)
    if a0 <= 0.01:
        return 0.0
    n = min(int(ease_frames), int(current.shape[0]))
    dev = _device()
    for s in range(0, n, 8):
        e = min(n, s + 8)
        x = current[s:e].to(dev).float()
        blur = gaussian_blur_frames(x, hf_radius)
        w = torch.tensor([0.5 * (1.0 + math.cos(math.pi * i / n)) for i in range(s, e)], dtype=torch.float32, device=dev).view(-1, 1, 1, 1)
        current[s:e] = (x * (1.0 - a0 * w) + blur * (a0 * w)).clamp_(0.0, 1.0).to(device=current.device, dtype=current.dtype)
    return float(a0)
