#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/auditors/mix_auditor.py - 成品对标原曲验收门禁插件 -> mix_audit.json
"""

import re
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..analyzers.acoustic_profiler import _band_energies_db, _db, _to_mono
from ..analyzers.features import analyze_master_fingerprint, analyze_sibilance_and_breath
from ..interfaces import AuditorPlugin, JobContext
from ..registry import AUDITORS


@AUDITORS.register("mix_reference_auditor")
class MixReferenceAuditor(AuditorPlugin):
    """成品对标原曲验收：最终 LUFS/TruePeak 校验 + 稀疏段人声贴合度对比"""

    description = "成品验收：EBU R128 响度/峰值校验、稀疏主歌段响度与人声融合度对标原曲"

    def audit(
        self,
        ctx: JobContext,
        targets: Dict[str, Any],
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        import numpy as np
        import soundfile as sf

        mix_path = Path(targets["mix_path"])
        target_lufs = float((params or {}).get("target_lufs", -14.0))
        target_tp = float((params or {}).get("target_tp", -1.0))

        # 1. FFmpeg loudnorm 精确测量最终成品 LUFS & True Peak
        res = subprocess.run(
            [
                ctx.ffmpeg_bin,
                "-hide_banner",
                "-i",
                str(mix_path),
                "-af",
                "loudnorm=I=-14:TP=-1:LRA=11:print_format=json",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", res.stderr or "", flags=re.DOTALL)
        measured_i = float(json.loads(m.group(0))["input_i"]) if m else -99.0
        measured_tp = float(json.loads(m.group(0))["input_tp"]) if m else 0.0
        measured_lra = float(json.loads(m.group(0))["input_lra"]) if m else 0.0

        # 2. 对标原曲检查稀疏主歌段 vs 满编副歌段的电平落差、15s 宏观动态漂移 + 长时频谱 (LTAS) 明暗度斜率差
        sparse_contrast_delta: Optional[float] = None
        macro_drift_max_db: Optional[float] = None
        ltas_tilt_delta_db: Optional[float] = None
        masking_300_5000_db: Optional[float] = None
        reverb_wet_dry_db: Optional[float] = None
        reverb_wd_delta_vs_orig_db: Optional[float] = None
        section_vi_delta_sparse_db: Optional[float] = None
        section_vi_delta_dense_db: Optional[float] = None

        profile: Dict[str, Any] = {}
        if ctx.song_profile_path.is_file():
            try:
                profile = json.loads(ctx.song_profile_path.read_text(encoding="utf-8"))
            except Exception:
                profile = {}

        eval_wav = targets.get("eval_wav")
        mix_m = None
        sr = 44100
        master_fp: Dict[str, Any] = {"measured": False}
        decoded_tmp: Optional[Path] = None
        mix_eval_path: Optional[Path] = None

        if eval_wav and Path(eval_wav).is_file():
            mix_eval_path = Path(eval_wav)
        elif mix_path.is_file():
            decoded_tmp = ctx.job_dir / "_audit_mix_tmp.wav"
            subprocess.run(
                [
                    ctx.ffmpeg_bin,
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(mix_path),
                    "-c:a",
                    "pcm_f32le",
                    "-ar",
                    "44100",
                    "-ac",
                    "2",
                    str(decoded_tmp),
                ],
                check=True,
            )
            mix_eval_path = decoded_tmp

        if mix_eval_path and mix_eval_path.is_file():
            try:
                master_fp = analyze_master_fingerprint(mix_eval_path)
            except Exception:
                master_fp = {"measured": False}

        if ctx.input_wav.is_file() and mix_eval_path and mix_eval_path.is_file():
            mix_y, sr = sf.read(str(mix_eval_path), dtype="float32")
            orig_y, osr = sf.read(str(ctx.input_wav), dtype="float32")
            mix_m = _to_mono(mix_y)
            orig_m = _to_mono(orig_y)

            # 成品 vs 原曲 LTAS 频谱明暗度斜率对比 (2.5-6.5kHz vs 150-350Hz)
            orig_spec = _band_energies_db(orig_m, osr)
            mix_spec = _band_energies_db(mix_m, sr)
            if orig_spec and mix_spec:
                orig_tilt = orig_spec.get("presence_harsh_2500_6500_rel_db", 0.0) - orig_spec.get("warmth_150_350_rel_db", 0.0)
                mix_tilt = mix_spec.get("presence_harsh_2500_6500_rel_db", 0.0) - mix_spec.get("warmth_150_350_rel_db", 0.0)
                ltas_tilt_delta_db = round(mix_tilt - orig_tilt, 2)

            # 15s 窗口宏观动态漂移对比（专抓 loudnorm 静默回退 dynamic AGC 导致的“主歌暴拉/副歌倒压”）
            dur_common = min(len(orig_m) / float(osr), len(mix_m) / float(sr))
            if dur_common >= 20.0:
                orig_ref = _db(float(np.sqrt(np.mean(orig_m ** 2))))
                mix_ref = _db(float(np.sqrt(np.mean(mix_m ** 2))))
                drifts: List[float] = []
                win_s = 15.0
                t0 = 0.0
                while t0 + 8.0 <= dur_common:
                    t1 = min(dur_common, t0 + win_s)
                    o_seg = orig_m[int(t0 * osr) : int(t1 * osr)]
                    m_seg = mix_m[int(t0 * sr) : int(t1 * sr)]
                    if len(o_seg) >= int(osr * 2) and len(m_seg) >= int(sr * 2):
                        o_db = _db(float(np.sqrt(np.mean(o_seg ** 2))))
                        if o_db > -38.0:
                            m_db = _db(float(np.sqrt(np.mean(m_seg ** 2))))
                            drifts.append(abs((m_db - mix_ref) - (o_db - orig_ref)))
                    t0 += win_s
                if drifts:
                    macro_drift_max_db = round(float(max(drifts)), 2)

            if profile:
                sections = profile.get("structure", {}).get("sections", [])
                sparse_secs = [s for s in sections if s.get("type") == "sparse" and s.get("has_vocal")]
                dense_secs = [s for s in sections if s.get("type") == "dense" and s.get("has_vocal")]
                if sparse_secs and dense_secs:
                    def _sec_rms_db(arr, rate, secs):
                        vals = []
                        for s in secs:
                            a = max(0, int(float(s["start_sec"]) * rate))
                            b = min(len(arr), int(float(s["end_sec"]) * rate))
                            if b > a:
                                vals.append(float(np.sqrt(np.mean(arr[a:b] ** 2))))
                        return _db(float(np.mean(vals))) if vals else -60.0

                    orig_diff = _sec_rms_db(orig_m, osr, dense_secs) - _sec_rms_db(orig_m, osr, sparse_secs)
                    mix_diff = _sec_rms_db(mix_m, sr, dense_secs) - _sec_rms_db(mix_m, sr, sparse_secs)
                    sparse_contrast_delta = round(mix_diff - orig_diff, 2)

        if decoded_tmp is not None:
            decoded_tmp.unlink(missing_ok=True)

        # 3. 真实混响湿干比审计 + 混音后人声二次齿音复检（防止后期 EQ/空气架/饱和把干声弄刺）
        voc_p = Path(targets["vocal_wav"]) if targets.get("vocal_wav") else (ctx.job_dir / "converted_vocals.wav")
        dry_p = Path(targets["dry_vocal_wav"]) if targets.get("dry_vocal_wav") else None
        post_dsp_sib_crest_db: Optional[float] = None
        post_dsp_sib_delta_db: Optional[float] = None
        post_dsp_fatigue_2k_4k2_delta_db: Optional[float] = None
        if dry_p and dry_p.is_file():
            try:
                dy_chk, dsr_chk = sf.read(str(dry_p), dtype="float32")
                dy_m = _to_mono(dy_chk)
                sib_post = analyze_sibilance_and_breath(dy_m, dsr_chk)
                if sib_post.get("measured"):
                    post_dsp_sib_crest_db = float(sib_post["sibilance_crest_db"])
                    orig_sib = (profile.get("sibilance_breath_profile") or {}).get("sibilance_crest_db")
                    if orig_sib is not None:
                        post_dsp_sib_delta_db = round(post_dsp_sib_crest_db - float(orig_sib), 2)
                if ctx.clean_vocals_wav.is_file() and len(dy_m) >= 4096 and dsr_chk >= 10000:
                    def _fat_2k_4k2(y_arr, rate: int) -> float:
                        n_fft_f, hop_f = 4096, 1024
                        nf_f = max(1, (len(y_arr) - n_fft_f) // hop_f)
                        fr = np.lib.stride_tricks.as_strided(
                            y_arr,
                            shape=(nf_f, n_fft_f),
                            strides=(y_arr.strides[0] * hop_f, y_arr.strides[0]),
                        )
                        rf = np.sqrt(np.mean(fr ** 2, axis=1) + 1e-12)
                        af = rf >= max(float(np.percentile(rf, 85)) * 0.15, 0.01)
                        if int(af.sum()) < 3:
                            af = np.ones(nf_f, dtype=bool)
                        wf = np.hanning(n_fft_f).astype(np.float32)
                        psd = np.mean(np.abs(np.fft.rfft(fr[af] * wf[None, :], axis=1)) ** 2, axis=0)
                        fq = np.fft.rfftfreq(n_fft_f, d=1.0 / rate)
                        ef = float(np.sum(psd[(fq >= 2000.0) & (fq <= 4200.0)])) + 1e-12
                        eb = float(np.sum(psd[(fq >= 350.0) & (fq <= 1800.0)])) + 1e-12
                        return round(10.0 * float(np.log10(ef / eb)), 2)

                    oy_f, osr_f = sf.read(str(ctx.clean_vocals_wav), dtype="float32")
                    post_dsp_fatigue_2k_4k2_delta_db = round(_fat_2k_4k2(dy_m, dsr_chk) - _fat_2k_4k2(_to_mono(oy_f), osr_f), 2)
            except Exception:
                pass
        if dry_p and dry_p.is_file() and voc_p.is_file() and dry_p.resolve() != voc_p.resolve():
            try:
                dy, dsr = sf.read(str(dry_p), dtype="float32")
                vy_w, vsr_w = sf.read(str(voc_p), dtype="float32")
                if dsr == vsr_w:
                    if dy.ndim == 1:
                        dy = np.stack([dy, dy], axis=1)
                    if vy_w.ndim == 1:
                        vy_w = np.stack([vy_w, vy_w], axis=1)
                    n_wd = min(len(dy), len(vy_w))
                    ch_wd = min(dy.shape[1], vy_w.shape[1])
                    if n_wd >= dsr // 2:
                        d_slice = dy[:n_wd, :ch_wd]
                        wet_only = vy_w[:n_wd, :ch_wd] - d_slice
                        d_rms_all = float(np.sqrt(np.mean(d_slice ** 2)))
                        w_rms_all = float(np.sqrt(np.mean(wet_only ** 2)))
                        if d_rms_all > 1e-6 and w_rms_all > 1e-7:
                            reverb_wet_dry_db = round(_db(w_rms_all) - _db(d_rms_all), 2)
                            orig_wd = (profile.get("reverb_profile") or {}).get("reverb_to_dry_db")
                            if orig_wd is not None:
                                reverb_wd_delta_vs_orig_db = round(reverb_wet_dry_db - float(orig_wd), 2)
            except Exception:
                pass

        # 4. 300-5000Hz 人声/伴奏频谱掩蔽比（优先基于挖槽后的 carved_inst_wav 测量真实残余掩蔽）+ 分段落 K-weighted V/I 偏差
        carved_inst_p = Path(targets["carved_inst_wav"]) if targets.get("carved_inst_wav") else None
        inst_p = Path(targets["inst_wav"]) if targets.get("inst_wav") else (
            ctx.instrumental_base_wav if ctx.instrumental_base_wav.is_file() else ctx.instrumental_wav
        )
        v_gain_lin = float(10.0 ** (float(targets.get("vocal_gain_db", 0.0)) / 20.0))
        i_gain_lin = float(10.0 ** (float(targets.get("inst_gain_db", 0.0)) / 20.0))
        masking_inst_p = carved_inst_p if (carved_inst_p and carved_inst_p.is_file()) else inst_p
        masking_used_carved = bool(carved_inst_p and carved_inst_p.is_file())
        if voc_p.is_file() and inst_p.is_file():
            try:
                from scipy.signal import butter, sosfilt
                from ..dsp.mix_nodes import _k_weighted_rms_db

                vy, vsr = sf.read(str(voc_p), dtype="float32")
                iy, isr = sf.read(str(inst_p), dtype="float32")
                vm, im = _to_mono(vy) * v_gain_lin, _to_mono(iy) * i_gain_lin
                if masking_used_carved:
                    ciy, cisr = sf.read(str(masking_inst_p), dtype="float32")
                    im_mask = _to_mono(ciy)  # carved_inst_wav 已包含 inst_gain
                else:
                    im_mask = im
                if vsr != isr:
                    import librosa

                    vm = librosa.resample(vm, orig_sr=vsr, target_sr=isr).astype(np.float32)
                    vsr = isr
                nm = min(len(vm), len(im), len(im_mask))
                if nm >= vsr:
                    nyq = vsr * 0.5
                    sos = butter(2, [300.0 / nyq, min(5000.0, nyq * 0.9) / nyq], btype="band", output="sos")
                    vb = sosfilt(sos, vm[:nm]).astype(np.float32)
                    ib = sosfilt(sos, im_mask[:nm]).astype(np.float32)
                    hop = max(1, int(vsr * 0.02))
                    nf = nm // hop
                    v_rms = np.sqrt(np.mean(vb[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
                    i_rms = np.sqrt(np.mean(ib[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
                    act = v_rms >= max(float(np.percentile(v_rms, 85)) * 0.15, 0.01)
                    if int(act.sum()) >= 5:
                        masking_300_5000_db = round(
                            _db(float(np.median(v_rms[act]))) - _db(float(np.median(i_rms[act]))), 2
                        )

                    # 分段落 K-weighted V/I 对标原曲
                    orig_inst_p = ctx.instrumental_base_wav if ctx.instrumental_base_wav.is_file() else ctx.instrumental_wav
                    if profile and ctx.clean_vocals_wav.is_file() and orig_inst_p.is_file():
                        ov_y, ov_sr = sf.read(str(ctx.clean_vocals_wav), dtype="float32")
                        ov_m = _to_mono(ov_y)
                        if ctx.reverb_tail_wav.is_file():
                            rt_y, rt_sr = sf.read(str(ctx.reverb_tail_wav), dtype="float32")
                            if rt_sr == ov_sr:
                                nrt = min(len(ov_m), len(rt_y))
                                ov_m = ov_m.copy()
                                ov_m[:nrt] += _to_mono(rt_y)[:nrt]
                        oi_y, oi_sr = sf.read(str(orig_inst_p), dtype="float32")
                        oi_m = _to_mono(oi_y)
                        sections = profile.get("structure", {}).get("sections", [])

                        def _sec_k_vi_delta(sec_type: str) -> Optional[float]:
                            deltas = []
                            for s in sections:
                                if s.get("type") != sec_type or not s.get("has_vocal"):
                                    continue
                                t0, t1 = float(s["start_sec"]), float(s["end_sec"])
                                a, b = max(0, int(t0 * vsr)), min(nm, int(t1 * vsr))
                                oa, ob = max(0, int(t0 * ov_sr)), min(len(ov_m), int(t1 * ov_sr))
                                ia, ib_ = max(0, int(t0 * oi_sr)), min(len(oi_m), int(t1 * oi_sr))
                                if b - a < vsr or ob - oa < ov_sr or ib_ - ia < oi_sr:
                                    continue
                                ov_seg = ov_m[oa:ob]
                                hop_o = max(1, int(ov_sr * 0.02))
                                nfo = len(ov_seg) // hop_o
                                if nfo < 5:
                                    continue
                                ov_f = ov_seg[: nfo * hop_o].reshape(nfo, hop_o)
                                oe = np.sqrt(np.mean(ov_f ** 2, axis=1) + 1e-12)
                                act_o = oe >= max(float(np.percentile(oe, 85)) * 0.15, 0.008)
                                if int(act_o.sum()) < 5:
                                    continue
                                hv = max(1, (b - a) // nfo)
                                hoi = max(1, (ib_ - ia) // nfo)
                                if nfo * hv > (b - a) or nfo * hoi > (ib_ - ia):
                                    continue
                                o_vi = _k_weighted_rms_db(ov_f[act_o].ravel(), ov_sr) - _k_weighted_rms_db(
                                    oi_m[ia : ia + nfo * hoi].reshape(nfo, hoi)[act_o].ravel(), oi_sr
                                )
                                c_vi = _k_weighted_rms_db(
                                    vm[a : a + nfo * hv].reshape(nfo, hv)[act_o].ravel(), vsr
                                ) - _k_weighted_rms_db(
                                    im[a : a + nfo * hv].reshape(nfo, hv)[act_o].ravel(), vsr
                                )
                                deltas.append(c_vi - o_vi)
                            return round(float(np.mean(deltas)), 2) if deltas else None

                        section_vi_delta_sparse_db = _sec_k_vi_delta("sparse")
                        section_vi_delta_dense_db = _sec_k_vi_delta("dense")
            except Exception:
                pass

        # 4.5 原唱和声泄漏硬审计（防止跨性别或强原唱叠唱以高电平混入成品造成原唱幽灵声）
        harm_source = str(targets.get("harmony_source", "none")).lower()
        harm_wav_t = Path(targets["harmony_wav"]) if targets.get("harmony_wav") else None
        effective_orig_harmony_peak_to_vocal_db: Optional[float] = None
        is_cross_register_cover = False
        if harm_source in ("original", "embedded_in_inst") and harm_wav_t and harm_wav_t.is_file() and voc_p.is_file():
            try:
                hy_a, hsr_a = sf.read(str(harm_wav_t), dtype="float32")
                vy_a, vsr_a = sf.read(str(voc_p), dtype="float32")
                if hy_a.ndim == 1:
                    hy_a = np.stack([hy_a, hy_a], axis=1)
                if vy_a.ndim == 1:
                    vy_a = np.stack([vy_a, vy_a], axis=1)
                if hsr_a != vsr_a:
                    import librosa

                    hy_a = np.stack(
                        [
                            librosa.resample(hy_a[:, 0], orig_sr=hsr_a, target_sr=vsr_a),
                            librosa.resample(hy_a[:, 1], orig_sr=hsr_a, target_sr=vsr_a),
                        ],
                        axis=1,
                    ).astype(np.float32)
                    hsr_a = vsr_a
                h_cfg_a = targets.get("harmony_cfg") or {}
                h_mid_s = float(h_cfg_a.get("mid_scale", 0.85)) if harm_source == "original" else 1.0
                h_side_s = float(h_cfg_a.get("side_scale", 1.25)) if harm_source == "original" else 1.0
                h_gain_lin_a = float(10.0 ** (float(targets.get("harmony_gain_db", -8.0)) / 20.0))
                hm = 0.5 * (hy_a[:, 0] + hy_a[:, 1]) * h_mid_s
                hs = 0.5 * (hy_a[:, 0] - hy_a[:, 1]) * h_side_s
                hy_eff = np.stack([hm + hs, hm - hs], axis=1) * h_gain_lin_a
                vy_eff = vy_a * v_gain_lin
                n_h = min(len(hy_eff), len(vy_eff))
                win_h = max(1, int(vsr_a * 5.0))
                hop_h = max(1, int(vsr_a * 2.5))
                diffs_h: List[float] = []
                if n_h >= win_h:
                    for s0_h in range(0, n_h - win_h + 1, hop_h):
                        hr = float(np.sqrt(np.mean(hy_eff[s0_h : s0_h + win_h] ** 2)))
                        vr = float(np.sqrt(np.mean(vy_eff[s0_h : s0_h + win_h] ** 2)))
                        if hr >= 0.005 and vr >= 0.008:
                            diffs_h.append(_db(hr) - _db(vr))
                elif n_h >= 512:
                    hr = float(np.sqrt(np.mean(hy_eff[:n_h] ** 2)))
                    vr = float(np.sqrt(np.mean(vy_eff[:n_h] ** 2)))
                    if hr >= 0.005 and vr >= 0.008:
                        diffs_h.append(_db(hr) - _db(vr))
                if diffs_h:
                    effective_orig_harmony_peak_to_vocal_db = round(float(np.percentile(diffs_h, 90)), 2)

                # 判断是否跨音域/跨性别翻唱
                hp_prof = profile.get("harmony_profile") or {}
                cross_st = float(hp_prof.get("cross_register_semitones", 0.0) or 0.0)
                if cross_st <= 0.0:
                    pp_prof = profile.get("pitch_profile") or {}
                    sp50 = float(pp_prof.get("src_p50_hz", 0.0) or 0.0)
                    cp_prof = targets.get("character_profile") or profile.get("character_profile") or {}
                    tp50 = float(
                        ((cp_prof.get("acoustic_profile") or {}).get("measured_vocal_range") or {}).get("target_p50_hz", 0.0)
                        or pp_prof.get("target_p50_hz", 0.0)
                        or 0.0
                    )
                    if sp50 > 40.0 and tp50 > 40.0:
                        cross_st = abs(12.0 * float(np.log2(tp50 / sp50)))
                conv_c = targets.get("convert_cfg") or {}
                oct_gap = abs(int(conv_c.get("pitch", 0)) - int(conv_c.get("inst_pitch", 0)))
                is_cross_register_cover = bool(cross_st >= 4.5 or oct_gap >= 6)
            except Exception:
                pass

        cfg = params or {}
        min_psr_db = float(cfg.get("min_psr_db", 6.5))
        min_phase_full = float(cfg.get("min_phase_corr_full", 0.10))
        min_phase_low = float(cfg.get("min_phase_corr_low_150hz", 0.70))
        max_orig_harm_db = float(
            cfg.get("max_orig_harmony_cross_db", -15.0)
            if is_cross_register_cover
            else cfg.get("max_orig_harmony_same_db", -10.0)
        )
        measured_psr_db = master_fp.get("psr_db") if master_fp.get("measured") else None
        phase_corr_full = master_fp.get("phase_corr_full") if master_fp.get("measured") else None
        phase_corr_low = master_fp.get("phase_corr_low_150hz") if master_fp.get("measured") else None

        warnings: List[str] = []
        repair_hints: List[Dict[str, Any]] = []

        if abs(measured_i - target_lufs) > 0.8:
            warnings.append(f"最终响度 {measured_i:.2f} LUFS 偏离目标 {target_lufs:.1f} LUFS")
            repair_hints.append(
                {
                    "param_path": "mix.master.target_lufs",
                    "action": "set",
                    "suggested_delta": target_lufs,
                    "bounds": [-16.0, -10.0],
                    "reason": f"实测响度 {measured_i:.2f} LUFS 偏离目标 {target_lufs:.1f} LUFS，检查 master.mode='linear_true_peak'",
                    "spans": [],
                }
            )
        if measured_tp > target_tp + 0.35:
            warnings.append(f"真实峰值 {measured_tp:.2f} dBTP 超过安全线 {target_tp:.1f} dBTP")
            repair_hints.append(
                {
                    "param_path": "mix.master.target_tp",
                    "action": "decrease",
                    "suggested_delta": -0.3,
                    "bounds": [-2.0, -1.0],
                    "reason": f"真峰值 {measured_tp:.2f} dBTP 超限，适当下调目标真峰值余量",
                    "spans": [],
                }
            )
        if measured_psr_db is not None and measured_psr_db < min_psr_db:
            warnings.append(
                f"母带瞬态动态比 PSR 过低 ({measured_psr_db:.2f} dB < {min_psr_db:.1f} dB)，存在砖墙过压/发闷风险，建议降低胶水压缩或适当降低目标响度"
            )
            repair_hints.append(
                {
                    "param_path": "mix.master.glue_ratio",
                    "action": "decrease",
                    "suggested_delta": -0.3,
                    "bounds": [1.2, 2.0],
                    "reason": f"PSR={measured_psr_db:.2f} dB 偏低，减弱母带胶水压缩恢复瞬态冲击力",
                    "spans": [],
                }
            )
        if measured_lra > 0.0 and measured_lra < 2.2:
            warnings.append(f"母带响度范围 LRA 过窄 ({measured_lra:.1f} LU < 2.2 LU)，动态被过度压扁")
            repair_hints.append(
                {
                    "param_path": "mix.master.glue_comp_enabled",
                    "action": "set",
                    "suggested_delta": False,
                    "bounds": [False, True],
                    "reason": f"LRA={measured_lra:.1f} LU 过窄，关闭母带压缩恢复动态呼吸感",
                    "spans": [],
                }
            )
        if phase_corr_full is not None and phase_corr_full < min_phase_full:
            warnings.append(
                f"成品全频立体声相位相关性过低 ({phase_corr_full:.2f} < {min_phase_full:.2f})，存在严重反相抵消风险"
            )
            repair_hints.append(
                {
                    "param_path": "mix.vocal_chain[studio_reverb_send].width",
                    "action": "decrease",
                    "suggested_delta": -0.20,
                    "bounds": [0.4, 1.0],
                    "reason": f"立体声相位相关性 {phase_corr_full:.2f} 偏低，收敛混响/和声立体声展宽",
                    "spans": [],
                }
            )
        if phase_corr_low is not None and phase_corr_low < min_phase_low:
            warnings.append(
                f"成品 150Hz 以下低频相位相关性偏低 ({phase_corr_low:.2f} < {min_phase_low:.2f})，手机单声道播放可能低音发虚"
            )
            repair_hints.append(
                {
                    "param_path": "mix.vocal_chain[studio_reverb_send].hp_hz",
                    "action": "increase",
                    "suggested_delta": 100.0,
                    "bounds": [200.0, 500.0],
                    "reason": f"低频相位相关性 {phase_corr_low:.2f} 偏低，抬高混响/和声高通消除低频侧声道串扰",
                    "spans": [],
                }
            )
        if sparse_contrast_delta is not None and sparse_contrast_delta < -3.0:
            warnings.append(
                f"成品稀疏段相对副歌偏响 {abs(sparse_contrast_delta):.1f} dB（开头可能过冲/动态倒挂），"
                f"建议检查母带是否为纯线性模式并收紧主歌电平"
            )
            repair_hints.append(
                {
                    "param_path": "mix.section_overrides.sparse.vocal_eq_dynamics.output_gain_db",
                    "action": "decrease",
                    "suggested_delta": round(max(-3.5, sparse_contrast_delta * 0.6), 2),
                    "bounds": [-6.0, 2.0],
                    "reason": f"稀疏段相对副歌偏响 {abs(sparse_contrast_delta):.1f} dB，收紧稀疏主歌输出电平",
                    "spans": [],
                }
            )
        if sparse_contrast_delta is not None and sparse_contrast_delta > 3.5:
            warnings.append(
                f"成品稀疏段相对副歌偏弱 {sparse_contrast_delta:.1f} dB，建议适当抬升主歌电平或开启 section_vi_matcher"
            )
            repair_hints.append(
                {
                    "param_path": "mix.section_overrides.sparse.vocal_eq_dynamics.output_gain_db",
                    "action": "increase",
                    "suggested_delta": round(min(3.0, sparse_contrast_delta * 0.5), 2),
                    "bounds": [-6.0, 4.0],
                    "reason": f"稀疏段相对副歌偏弱 {sparse_contrast_delta:.1f} dB，适度抬升主歌电平",
                    "spans": [],
                }
            )
        if macro_drift_max_db is not None and macro_drift_max_db > 3.5:
            warnings.append(
                f"成品 15s 滑窗宏观动态相对原曲最大漂移 {macro_drift_max_db:.2f} dB (>3.5dB)，"
                f"疑似母带发生非预期动态压缩或分段音量失衡"
            )
            repair_hints.append(
                {
                    "param_path": "mix.balance.vi_match_enabled",
                    "action": "set",
                    "suggested_delta": True,
                    "bounds": [False, True],
                    "reason": f"15s 宏观动态漂移 {macro_drift_max_db:.2f} dB，启用 K-weighted 分段 V/I 自动对齐",
                    "spans": [],
                }
            )
        if reverb_wet_dry_db is not None and reverb_wet_dry_db > -6.5:
            warnings.append(
                f"人声实测混响湿干比过高 ({reverb_wet_dry_db:+.2f} dB > -6.5dB)，存在明显混响失控/澡堂感，请降低 wet_level 或加强 ducking"
            )
            repair_hints.append(
                {
                    "param_path": "mix.vocal_chain[studio_reverb_send].wet_level",
                    "action": "decrease",
                    "suggested_delta": -0.06,
                    "bounds": [0.05, 0.35],
                    "reason": f"实测混响湿干比 {reverb_wet_dry_db:+.2f} dB 过高，压低湿声发送量",
                    "spans": [],
                }
            )
        elif reverb_wd_delta_vs_orig_db is not None and reverb_wd_delta_vs_orig_db > 2.5:
            warnings.append(
                f"人声实测混响湿干比超出原曲 {reverb_wd_delta_vs_orig_db:+.2f} dB（当前 {reverb_wet_dry_db:+.2f} dB），建议降低 studio_reverb_send.wet_level"
            )
            repair_hints.append(
                {
                    "param_path": "mix.vocal_chain[studio_reverb_send].wet_level",
                    "action": "decrease",
                    "suggested_delta": -0.04,
                    "bounds": [0.05, 0.35],
                    "reason": f"混响湿干比超出原曲 {reverb_wd_delta_vs_orig_db:+.2f} dB",
                    "spans": [],
                }
            )
        if section_vi_delta_sparse_db is not None and abs(section_vi_delta_sparse_db) > 2.5:
            direction = "偏响" if section_vi_delta_sparse_db > 0 else "偏小/被埋"
            warnings.append(
                f"稀疏段 K-weighted 人声/伴奏比相对原曲{direction} ({section_vi_delta_sparse_db:+.2f} dB)，建议调整主歌电平或启用 vi_match_enabled"
            )
            repair_hints.append(
                {
                    "param_path": "mix.section_overrides.sparse.vocal_eq_dynamics.output_gain_db",
                    "action": "decrease" if section_vi_delta_sparse_db > 0 else "increase",
                    "suggested_delta": round(-section_vi_delta_sparse_db * 0.7, 2),
                    "bounds": [-6.0, 4.0],
                    "reason": f"稀疏段 V/I 偏差 {section_vi_delta_sparse_db:+.2f} dB",
                    "spans": [],
                }
            )
        if section_vi_delta_dense_db is not None and abs(section_vi_delta_dense_db) > 2.5:
            direction = "偏响/贴图" if section_vi_delta_dense_db > 0 else "偏小/被伴奏淹没"
            warnings.append(
                f"满编副歌段 K-weighted 人声/伴奏比相对原曲{direction} ({section_vi_delta_dense_db:+.2f} dB)，建议调整 vocal_gain_db 或启用 vi_match_enabled"
            )
            repair_hints.append(
                {
                    "param_path": "mix.balance.vocal_gain_db",
                    "action": "decrease" if section_vi_delta_dense_db > 0 else "increase",
                    "suggested_delta": round(-section_vi_delta_dense_db * 0.7, 2),
                    "bounds": [-4.0, 4.0],
                    "reason": f"满编段 V/I 偏差 {section_vi_delta_dense_db:+.2f} dB",
                    "spans": [],
                }
            )
        if ltas_tilt_delta_db is not None and abs(ltas_tilt_delta_db) > 4.0:
            direction = "偏亮/偏薄" if ltas_tilt_delta_db > 0 else "偏暗/偏闷"
            warnings.append(
                f"成品相对原曲整体频谱倾斜度{direction} ({ltas_tilt_delta_db:+.2f} dB)，建议微调人声 warm_db / presence_db"
            )
            repair_hints.append(
                {
                    "param_path": "mix.vocal_chain[vocal_eq_dynamics].presence_db",
                    "action": "decrease" if ltas_tilt_delta_db > 0 else "increase",
                    "suggested_delta": -1.5 if ltas_tilt_delta_db > 0 else 1.5,
                    "bounds": [-4.0, 3.5],
                    "reason": f"成品 LTAS 明暗倾斜差 {ltas_tilt_delta_db:+.2f} dB",
                    "spans": [],
                }
            )
        if post_dsp_sib_delta_db is not None and post_dsp_sib_delta_db > 4.5:
            warnings.append(
                f"混音后人声 6-9kHz 齿音尖峰仍高出原唱 {post_dsp_sib_delta_db:+.2f} dB，建议加强 dynamic_deesser 或减弱 air_db"
            )
            repair_hints.append(
                {
                    "param_path": "mix.vocal_chain[dynamic_deesser].max_reduction_db",
                    "action": "decrease",
                    "suggested_delta": -1.5,
                    "bounds": [-7.0, -2.0],
                    "reason": f"混音后二次复检齿音尖峰偏高 {post_dsp_sib_delta_db:+.2f} dB",
                    "spans": [],
                }
            )
        if post_dsp_fatigue_2k_4k2_delta_db is not None and post_dsp_fatigue_2k_4k2_delta_db > 2.8:
            warnings.append(
                f"混音后人声 2.0-4.2kHz 听觉疲劳区高出原唱 {post_dsp_fatigue_2k_4k2_delta_db:+.2f} dB，存在刮耳/贴图感风险，建议降低 presence_db 并确保 parallel_vocal_crush.lp_hz <= 1600Hz"
            )
            repair_hints.append(
                {
                    "param_path": "mix.vocal_chain[vocal_eq_dynamics].presence_db",
                    "action": "decrease",
                    "suggested_delta": round(max(-2.5, -(post_dsp_fatigue_2k_4k2_delta_db - 2.0)), 2),
                    "bounds": [-4.0, 0.5],
                    "reason": f"混音后 2.0-4.2kHz 窄带听觉疲劳偏移 {post_dsp_fatigue_2k_4k2_delta_db:+.2f} dB",
                    "spans": [],
                }
            )
        if (
            effective_orig_harmony_peak_to_vocal_db is not None
            and effective_orig_harmony_peak_to_vocal_db > max_orig_harm_db
        ):
            reg_tag = "跨性别/跨音域" if is_cross_register_cover else "同音域"
            warnings.append(
                f"检测到未转换原唱和声高电平泄漏（source='{harm_source}', {reg_tag}翻唱, "
                f"局部有效和声/主唱={effective_orig_harmony_peak_to_vocal_db:+.2f} dB > 阈值 {max_orig_harm_db:+.1f} dB），"
                f"听众将清晰听到原唱跟唱/幽灵声；请设 mix.harmony.source='none'（副歌可启用 vocal_stereo_doubler）或转成目标角色和声"
            )
            repair_hints.append(
                {
                    "param_path": "mix.harmony.source",
                    "action": "set",
                    "suggested_delta": "none",
                    "bounds": ["none", "converted"],
                    "reason": (
                        f"原唱和声局部峰值达主唱 {effective_orig_harmony_peak_to_vocal_db:+.2f} dB "
                        f"(>{max_orig_harm_db:+.1f} dB 红线)，彻底关闭原唱和声以消除原唱泄漏"
                    ),
                    "spans": [],
                }
            )
        if masking_300_5000_db is not None and masking_300_5000_db < -6.5:
            warnings.append(
                f"300-5000Hz 中频人声相对伴奏过低 ({masking_300_5000_db:+.2f} dB < -6.5 dB)，人声存在被伴奏淹没风险"
            )
            repair_hints.append(
                {
                    "param_path": "mix.balance.max_duck_db",
                    "action": "increase",
                    "suggested_delta": 0.8,
                    "bounds": [1.5, 3.8],
                    "reason": f"中频残余掩蔽比 {masking_300_5000_db:+.2f} dB，加深 M/S 动态挖槽让位",
                    "spans": [],
                }
            )

        return {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "repair_hints": repair_hints,
            "metrics": {
                "measured_lufs": round(measured_i, 2),
                "measured_true_peak_dbtp": round(measured_tp, 2),
                "measured_lra": round(measured_lra, 2),
                "measured_psr_db": measured_psr_db,
                "phase_corr_full": phase_corr_full,
                "phase_corr_low_150hz": phase_corr_low,
                "sparse_to_dense_contrast_delta_db": sparse_contrast_delta,
                "macro_dynamic_drift_max_db": macro_drift_max_db,
                "reverb_wet_dry_db": reverb_wet_dry_db,
                "reverb_wd_delta_vs_orig_db": reverb_wd_delta_vs_orig_db,
                "section_vi_delta_sparse_db": section_vi_delta_sparse_db,
                "section_vi_delta_dense_db": section_vi_delta_dense_db,
                "ltas_tilt_delta_db": ltas_tilt_delta_db,
                "vocal_inst_masking_300_5000_db": masking_300_5000_db,
                "masking_measured_post_carve": masking_used_carved,
                "post_dsp_sibilance_crest_db": post_dsp_sib_crest_db,
                "post_dsp_sibilance_delta_db": post_dsp_sib_delta_db,
                "post_dsp_fatigue_2k_4k2_delta_db": post_dsp_fatigue_2k_4k2_delta_db,
                "harmony_source": harm_source,
                "effective_orig_harmony_peak_to_vocal_db": effective_orig_harmony_peak_to_vocal_db,
                "is_cross_register_cover": is_cross_register_cover,
            },
        }
