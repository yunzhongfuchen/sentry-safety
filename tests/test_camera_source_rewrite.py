"""摄像头源地址归一化测试（公网网关 → 主机内网可达地址）"""

import json

import backend.config as cfg


class TestNormalizeSourceUrl:
    def test_public_gateway_is_rewritten(self):
        src = "http://218.88.34.194:81/rtp/51011500001130000001_51011500001310000001.live.mp4"
        out = cfg.normalize_source_url(src)
        assert "192.168.6.2:81" in out
        assert "218.88.34.194" not in out

    def test_internal_url_untouched(self):
        src = "http://192.168.6.2:81/rtp/a_b.live.mp4?originTypeStr=rtp_push"
        assert cfg.normalize_source_url(src) == src

    def test_non_string_untouched(self):
        assert cfg.normalize_source_url(None) is None
        assert cfg.normalize_source_url(123) == 123
        assert cfg.normalize_source_url("") == ""

    def test_env_override_replaces_default_map(self, monkeypatch):
        monkeypatch.setenv("CAMERA_SOURCE_REWRITE", "10.0.0.9:81=192.168.6.2:81")
        assert (
            cfg.normalize_source_url("http://10.0.0.9:81/x")
            == "http://192.168.6.2:81/x"
        )
        # 覆盖后默认映射失效
        assert "218.88.34.194" in cfg.normalize_source_url("http://218.88.34.194:81/x")


class TestPersistNormalized:
    def test_save_rewrites_before_write(self, tmp_path, monkeypatch):
        target = tmp_path / "cameras.json"
        monkeypatch.setattr(cfg, "CAMERAS_CONFIG_FILE", target)
        monkeypatch.setattr(cfg, "CONFIG_DIR", tmp_path)

        ok = cfg.save_camera_configs(
            [{"camera_id": "c1", "source": "http://218.88.34.194:81/rtp/x.live.mp4"}]
        )
        assert ok is True
        raw = json.loads(target.read_text(encoding="utf-8"))
        assert "192.168.6.2:81" in raw["cameras"][0]["source"]

    def test_save_does_not_mutate_caller(self, tmp_path, monkeypatch):
        target = tmp_path / "cameras.json"
        monkeypatch.setattr(cfg, "CAMERAS_CONFIG_FILE", target)
        monkeypatch.setattr(cfg, "CONFIG_DIR", tmp_path)

        rows = [{"camera_id": "c1", "source": "http://218.88.34.194:81/rtp/x.live.mp4"}]
        cfg.save_camera_configs(rows)
        assert "218.88.34.194" in rows[0]["source"]

    def test_load_self_heals_public_source(self, tmp_path, monkeypatch):
        target = tmp_path / "cameras.json"
        target.write_text(
            json.dumps(
                {
                    "cameras": [
                        {
                            "camera_id": "c2",
                            "source": "http://218.88.34.194:81/rtp/y.live.mp4",
                            "algorithms": {},
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(cfg, "CAMERAS_CONFIG_FILE", target)
        monkeypatch.setattr(cfg, "CONFIG_DIR", tmp_path)

        loaded = cfg.load_camera_configs()
        assert "192.168.6.2:81" in loaded[0]["source"]
        # 自愈后落盘
        raw = json.loads(target.read_text(encoding="utf-8"))
        assert "192.168.6.2:81" in raw["cameras"][0]["source"]
