#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
coverharness/core/cache.py - 基于 SHA256 的内容寻址音频缓存
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    from ..schema.manifest import AudioArtifact

logger = logging.getLogger(__name__)


def _normalize_key(cache_key: str) -> str:
    key = str(cache_key).strip().lower()
    if len(key) < 2 or "/" in key or "\\" in key or ".." in key:
        raise ValueError(f"非法 cache_key: {cache_key!r}")
    return key


class ContentAddressableCache:
    """按 cache_key[:2]/cache_key<ext> 分片的内容寻址缓存，零 import 副作用。"""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)

    @staticmethod
    def make_key(
        source_sha256: str,
        engine: str,
        sub_persona: str,
        seed: int,
        params: Dict[str, Any],
        character_id: str = "",
    ) -> str:
        """生成规范化 JSON 的 SHA256 hex 摘要（参数键序无关，任意微变均变更摘要）。"""
        payload = {
            "source_sha256": str(source_sha256),
            "engine": str(engine),
            "sub_persona": str(sub_persona),
            "seed": int(seed),
            "params": params,
            "character_id": str(character_id),
        }
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _shard_dir(self, cache_key: str) -> Path:
        key = _normalize_key(cache_key)
        return self.cache_dir / key[:2]

    def _meta_path(self, cache_key: str) -> Path:
        key = _normalize_key(cache_key)
        return self.cache_dir / key[:2] / f"{key}.meta.json"

    def _find_cached_audio(self, cache_key: str) -> Optional[Path]:
        key = _normalize_key(cache_key)
        shard = self.cache_dir / key[:2]
        if not shard.is_dir():
            return None
        candidates = sorted(
            p
            for p in shard.iterdir()
            if p.is_file()
            and p.name.startswith(f"{key}.")
            and not p.name.endswith(".meta.json")
            and not p.name.endswith(".tmp")
            and p.stat().st_size > 0
        )
        return candidates[0] if candidates else None

    def has(self, cache_key: str) -> bool:
        return self.get(cache_key) is not None

    def get(self, cache_key: str) -> Optional[Path]:
        return self._find_cached_audio(cache_key)

    def put(
        self,
        cache_key: str,
        audio_path: Path,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AudioArtifact:
        from ..utils.audio import audio_artifact_from_file

        key = _normalize_key(cache_key)
        src = Path(audio_path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"待写入缓存的音频文件不存在: {src}")

        shard = self._shard_dir(key)
        shard.mkdir(parents=True, exist_ok=True)
        ext = src.suffix.lower() or ".wav"
        dst = (shard / f"{key}{ext}").resolve()

        if src != dst:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{key}.", suffix=".tmp", dir=str(shard))
            os.close(fd)
            try:
                shutil.copy2(src, tmp_name)
                os.replace(tmp_name, dst)
            except Exception:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise

        if metadata is not None:
            meta_file = self._meta_path(key)
            meta_payload = json.dumps(metadata, indent=2, ensure_ascii=False, sort_keys=True, default=str)
            fd, tmp_meta = tempfile.mkstemp(prefix=f".{key}.meta.", suffix=".tmp", dir=str(shard))
            try:
                with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                    fh.write(meta_payload)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_meta, meta_file)
            except Exception:
                if os.path.exists(tmp_meta):
                    os.unlink(tmp_meta)
                raise

        return audio_artifact_from_file(dst)

    def get_metadata(self, cache_key: str) -> Optional[Dict[str, Any]]:
        meta_file = self._meta_path(cache_key)
        if not meta_file.is_file():
            return None
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("读取缓存元数据失败 (%s): %s", meta_file, exc)
            return None
        return data if isinstance(data, dict) else None
