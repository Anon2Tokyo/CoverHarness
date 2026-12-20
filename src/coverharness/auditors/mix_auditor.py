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

        # 2. 对标原曲检查稀疏主歌段 vs 满编副歌段的电平落差 + 长时频谱 (LTAS) 明暗度斜率差
        sparse_contrast_delta: Optional[float] = None
        ltas_tilt_delta_db: Optional[float] = None
        masking_300_5000_db: Optional[float] = None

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

            if ctx.song_profile_path.is_file():
                profile = json.loads(ctx.song_profile_path.read_text(encoding="utf-8"))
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

        # 3. 300-5000Hz 人声/伴奏频谱掩蔽比评估（若传入或存在最终干声与伴奏轨）
        voc_p = Path(targets["vocal_wav"]) if targets.get("vocal_wav") else (ctx.job_dir / "converted_vocals.wav")
        inst_p = Path(targets["inst_wav"]) if targets.get("inst_wav") else (
            ctx.instrumental_base_wav if ctx.instrumental_base_wav.is_file() else ctx.instrumental_wav
        )
        if voc_p.is_file() and inst_p.is_file():
            try:
                from scipy.signal import butter, sosfilt

                vy, vsr = sf.read(str(voc_p), dtype="float32")
                iy, isr = sf.read(str(inst_p), dtype="float32")
                vm, im = _to_mono(vy), _to_mono(iy)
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
            except Exception:
                pass

        warnings: List[str] = []
        if abs(measured_i - target_lufs) > 0.8:
            warnings.append(f"最终响度 {measured_i:.2f} LUFS 偏离目标 {target_lufs:.1f} LUFS")
        if measured_tp > target_tp + 0.35:
            warnings.append(f"真实峰值 {measured_tp:.2f} dBTP 超过安全线 {target_tp:.1f} dBTP")
        if sparse_contrast_delta is not None and sparse_contrast_delta < -3.0:
            warnings.append(
                f"成品稀疏段相对副歌偏响 {abs(sparse_contrast_delta):.1f} dB（开头可能过冲/发干），"
                f"建议关闭或收紧 vocal_rider.max_boost_db"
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
                "ltas_tilt_delta_db": ltas_tilt_delta_db,
                "vocal_inst_masking_300_5000_db": masking_300_5000_db,
            },
        }
