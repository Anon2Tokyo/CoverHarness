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
        if ctx.input_wav.is_file():
            if eval_wav and Path(eval_wav).is_file():
                mix_y, sr = sf.read(str(eval_wav), dtype="float32")
            else:
                tmp_wav = ctx.job_dir / "_audit_mix_tmp.wav"
                subprocess.run(
                    [
                        ctx.ffmpeg_bin,
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-i",
                        str(mix_path),
                        "-ar",
                        "44100",
                        "-ac",
                        "2",
                        str(tmp_wav),
                    ],
                    check=True,
                )
                mix_y, sr = sf.read(str(tmp_wav), dtype="float32")
                tmp_wav.unlink(missing_ok=True)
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

        # 3. 真实混响湿干比审计 (dry_vocal_wav vs vocal_wav，保持立体声总能量避免下混抵消 Side 湿声)
        voc_p = Path(targets["vocal_wav"]) if targets.get("vocal_wav") else (ctx.job_dir / "converted_vocals.wav")
        dry_p = Path(targets["dry_vocal_wav"]) if targets.get("dry_vocal_wav") else None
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

        # 4. 300-5000Hz 人声/伴奏频谱掩蔽比 + 分段落 K-weighted V/I 偏差评估（计入实际 mix gain）
        inst_p = Path(targets["inst_wav"]) if targets.get("inst_wav") else (
            ctx.instrumental_base_wav if ctx.instrumental_base_wav.is_file() else ctx.instrumental_wav
        )
        v_gain_lin = float(10.0 ** (float(targets.get("vocal_gain_db", 0.0)) / 20.0))
        i_gain_lin = float(10.0 ** (float(targets.get("inst_gain_db", 0.0)) / 20.0))
        if voc_p.is_file() and inst_p.is_file():
            try:
                from scipy.signal import butter, sosfilt
                from ..dsp.mix_nodes import _k_weighted_rms_db

                vy, vsr = sf.read(str(voc_p), dtype="float32")
                iy, isr = sf.read(str(inst_p), dtype="float32")
                vm, im = _to_mono(vy) * v_gain_lin, _to_mono(iy) * i_gain_lin
                if vsr != isr:
                    import librosa

                    vm = librosa.resample(vm, orig_sr=vsr, target_sr=isr).astype(np.float32)
                    vsr = isr
                nm = min(len(vm), len(im))
                if nm >= vsr:
                    nyq = vsr * 0.5
                    sos = butter(2, [300.0 / nyq, min(5000.0, nyq * 0.9) / nyq], btype="band", output="sos")
                    vb = sosfilt(sos, vm[:nm]).astype(np.float32)
                    ib = sosfilt(sos, im[:nm]).astype(np.float32)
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

        warnings: List[str] = []
        if abs(measured_i - target_lufs) > 0.8:
            warnings.append(f"最终响度 {measured_i:.2f} LUFS 偏离目标 {target_lufs:.1f} LUFS")
        if measured_tp > target_tp + 0.35:
            warnings.append(f"真实峰值 {measured_tp:.2f} dBTP 超过安全线 {target_tp:.1f} dBTP")
        if sparse_contrast_delta is not None and sparse_contrast_delta < -3.0:
            warnings.append(
                f"成品稀疏段相对副歌偏响 {abs(sparse_contrast_delta):.1f} dB（开头可能过冲/动态倒挂），"
                f"建议检查母带是否为纯线性模式并收紧主歌电平"
            )
        if sparse_contrast_delta is not None and sparse_contrast_delta > 3.5:
            warnings.append(
                f"成品稀疏段相对副歌偏弱 {sparse_contrast_delta:.1f} dB，建议适当抬升主歌电平或开启 section_vi_matcher"
            )
        if macro_drift_max_db is not None and macro_drift_max_db > 3.5:
            warnings.append(
                f"成品 15s 滑窗宏观动态相对原曲最大漂移 {macro_drift_max_db:.2f} dB (>3.5dB)，"
                f"疑似母带发生非预期动态压缩或分段音量失衡"
            )
        if reverb_wet_dry_db is not None and reverb_wet_dry_db > -6.5:
            warnings.append(
                f"人声实测混响湿干比过高 ({reverb_wet_dry_db:+.2f} dB > -6.5dB)，存在明显混响失控/澡堂感，请降低 wet_level 或加强 ducking"
            )
        elif reverb_wd_delta_vs_orig_db is not None and reverb_wd_delta_vs_orig_db > 2.5:
            warnings.append(
                f"人声实测混响湿干比超出原曲 {reverb_wd_delta_vs_orig_db:+.2f} dB（当前 {reverb_wet_dry_db:+.2f} dB），建议降低 studio_reverb_send.wet_level"
            )
        if section_vi_delta_sparse_db is not None and abs(section_vi_delta_sparse_db) > 2.5:
            direction = "偏响" if section_vi_delta_sparse_db > 0 else "偏小/被埋"
            warnings.append(
                f"稀疏段 K-weighted 人声/伴奏比相对原曲{direction} ({section_vi_delta_sparse_db:+.2f} dB)，建议调整主歌电平或启用 vi_match_enabled"
            )
        if section_vi_delta_dense_db is not None and abs(section_vi_delta_dense_db) > 2.5:
            direction = "偏响/贴图" if section_vi_delta_dense_db > 0 else "偏小/被伴奏淹没"
            warnings.append(
                f"满编副歌段 K-weighted 人声/伴奏比相对原曲{direction} ({section_vi_delta_dense_db:+.2f} dB)，建议调整 vocal_gain_db 或启用 vi_match_enabled"
            )
        if ltas_tilt_delta_db is not None and abs(ltas_tilt_delta_db) > 4.0:
            direction = "偏亮/偏薄" if ltas_tilt_delta_db > 0 else "偏暗/偏闷"
            warnings.append(
                f"成品相对原曲整体频谱倾斜度{direction} ({ltas_tilt_delta_db:+.2f} dB)，建议微调人声 warm_db / presence_db"
            )

        return {
            "passed": len(warnings) == 0,
            "warnings": warnings,
            "metrics": {
                "measured_lufs": round(measured_i, 2),
                "measured_true_peak_dbtp": round(measured_tp, 2),
                "measured_lra": round(measured_lra, 2),
                "sparse_to_dense_contrast_delta_db": sparse_contrast_delta,
                "macro_dynamic_drift_max_db": macro_drift_max_db,
                "reverb_wet_dry_db": reverb_wet_dry_db,
                "reverb_wd_delta_vs_orig_db": reverb_wd_delta_vs_orig_db,
                "section_vi_delta_sparse_db": section_vi_delta_sparse_db,
                "section_vi_delta_dense_db": section_vi_delta_dense_db,
                "ltas_tilt_delta_db": ltas_tilt_delta_db,
                "vocal_inst_masking_300_5000_db": masking_300_5000_db,
            },
        }
