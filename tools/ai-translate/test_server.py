import unittest

import server


class TestChunk(unittest.TestCase):
    def test_short(self):
        self.assertEqual(server.chunk_text("Hello. World!"), ["Hello. World!"])

    def test_split_on_limit(self):
        text = " ".join(["Sentence number %d." % i for i in range(200)])
        chunks = server.chunk_text(text, limit=1500)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 1600 for c in chunks))


class TestTranslate(unittest.TestCase):
    def test_text_uses_system_context(self):
        seen = []
        orig = server.chat

        def fake(model, messages, max_tokens=1024, extra=None):
            seen.append((model, messages, extra))
            return "Привет"

        server.chat = fake
        try:
            out = server.translate_text("Hello", "en", "ru")
        finally:
            server.chat = orig
        self.assertEqual(out, "Привет")
        self.assertEqual(seen[0][1][0]["role"], "system")
        self.assertIn("Fantasy", seen[0][1][0]["content"])
        self.assertIn("компания", seen[0][1][0]["content"])

    def test_regions_json_mapping(self):
        orig = server.chat

        def fake(model, messages, max_tokens=1024, extra=None):
            return '{"translations": ["Первый", "Второй"]}'

        server.chat = fake
        try:
            out = server.translate_regions([{"text": "One"}, {"text": "Two"}], "en", "ru")
        finally:
            server.chat = orig
        self.assertEqual(out, ["Первый", "Второй"])


class TestOcrGrouping(unittest.TestCase):
    def test_merges_lines_in_one_bubble(self):
        lines = [
            {"text": "LINE ONE", "x1": 100, "y1": 100, "x2": 300, "y2": 120, "h": 20},
            {"text": "LINE TWO", "x1": 110, "y1": 125, "x2": 310, "y2": 145, "h": 20},
            {"text": "OTHER", "x1": 500, "y1": 500, "x2": 600, "y2": 520, "h": 20},
        ]
        groups = server.group_ocr_lines(lines)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0]["text"], "LINE ONE LINE TWO")

    def test_dedupe_overlap(self):
        lines = [
            {"text": "HELLO", "x1": 10, "y1": 100, "x2": 100, "y2": 120, "h": 20, "score": 0.8},
            {"text": "HELLO", "x1": 11, "y1": 101, "x2": 101, "y2": 121, "h": 20, "score": 0.9},
        ]
        self.assertEqual(len(server.dedupe_ocr_lines(lines)), 1)

    def test_watermark_domains_filtered(self):
        for text in ("manhuatop.org", "KAYNSCAN.COM", "Join Our Discord", "ASURASCANS.COM"):
            self.assertFalse(server.is_useful_region(text))


class TestOcrRegions(unittest.TestCase):
    def test_parses_bbox_and_bbox_2d(self):
        orig = server.chat
        server.chat = lambda *a, **k: ('{"regions":[{"text":"Hi","bbox_2d":[1,2,3,4]},'
                                       '{"text":"bad","bbox":[1,2]}]}')
        try:
            self.assertEqual(server.ocr_regions("AAAA"), [{"text": "Hi", "bbox": [1, 2, 3, 4]}])
        finally:
            server.chat = orig

class TestPageCache(unittest.TestCase):
    def test_key_uses_crc_not_image(self):
        import base64
        import zlib

        img = b"fake-image-bytes"
        b64 = base64.b64encode(img).decode()
        crc = zlib.crc32(img) & 0xFFFFFFFF
        key = server.page_cache_key(b64, "en", "ru", regions=True)
        self.assertIn("crc=%08x" % crc, key)
        self.assertNotIn(b64, key)
        other = base64.b64encode(img + b"x").decode()
        self.assertNotEqual(key, server.page_cache_key(other, "en", "ru", regions=True))

    def test_page_cache_roundtrip_by_crc(self):
        import base64
        import tempfile
        import zlib
        from pathlib import Path

        img = b"fake-image-bytes"
        b64 = base64.b64encode(img).decode()
        calls = []
        orig = (server.CACHE_DIR, server.DEBUG_DIR, server.rapid_ocr_lines, server.ocr_rapid_regions)
        with tempfile.TemporaryDirectory() as d:
            server.CACHE_DIR = Path(d)
            server.DEBUG_DIR = None
            server.rapid_ocr_lines = lambda b: [{"text": "HELLO", "bbox": [1, 2, 3, 4]}]

            def fake_ocr(*a, **k):
                calls.append(1)
                return [{"text": "HELLO", "translated_text": "ПРИВЕТ", "bbox": [1, 2, 3, 4]}]

            server.ocr_rapid_regions = fake_ocr
            try:
                first = server.translate_page(b64, "en", "ru", regions=True)
                second = server.translate_page(b64, "en", "ru", regions=True)
            finally:
                (
                    server.CACHE_DIR,
                    server.DEBUG_DIR,
                    server.rapid_ocr_lines,
                    server.ocr_rapid_regions,
                ) = orig
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(second["crc"], "%08x" % (zlib.crc32(img) & 0xFFFFFFFF))
        self.assertEqual(
            second["regions"],
            [{"text": "HELLO", "translated_text": "ПРИВЕТ", "bbox": [1, 2, 3, 4]}],
        )

    def test_watermark_only_page_skips_vision_fallback(self):
        import base64
        import tempfile
        from pathlib import Path

        b64 = base64.b64encode(b"credits-image").decode()
        fallback_called = []
        orig = (server.CACHE_DIR, server.DEBUG_DIR, server.rapid_ocr_lines, server.ocr_translate_regions)
        with tempfile.TemporaryDirectory() as d:
            server.CACHE_DIR = Path(d)
            server.DEBUG_DIR = None
            server.rapid_ocr_lines = lambda b: [{"text": "PLEASE SUPPORT ME ON:", "bbox": [0, 0, 10, 10]}]
            server.ocr_translate_regions = lambda *a, **k: fallback_called.append(1) or []
            try:
                out = server.translate_page(b64, "en", "ru", regions=True)
            finally:
                (
                    server.CACHE_DIR,
                    server.DEBUG_DIR,
                    server.rapid_ocr_lines,
                    server.ocr_translate_regions,
                ) = orig
        self.assertEqual(out["regions"], [])
        self.assertEqual(fallback_called, [])


class TestQueue(unittest.TestCase):
    def test_fifo_and_dedupe(self):
        import threading

        order = []
        gate = threading.Event()

        def first():
            gate.wait(1)
            order.append(1)
            return 1

        future1 = server.enqueue_translate("test-fifo-1", first, "first")
        future2 = server.enqueue_translate("test-fifo-2", lambda: order.append(2) or 2, "second")
        future2dup = server.enqueue_translate("test-fifo-2", lambda: order.append(3) or 3, "second-dup")
        gate.set()
        self.assertEqual(future1.result(2), 1)
        self.assertEqual(future2.result(2), 2)
        self.assertEqual(future2dup.result(2), 2)
        self.assertEqual(order, [1, 2])

    def test_cache_hit_bypasses_queue(self):
        import base64
        import tempfile
        from pathlib import Path

        b64 = base64.b64encode(b"cached-image").decode()
        orig = (server.CACHE_DIR, server.enqueue_translate)
        with tempfile.TemporaryDirectory() as d:
            server.CACHE_DIR = Path(d)
            key = server.page_cache_key(b64, "en", "ru", regions=True)
            server.cache_put(key, {"regions": [{"text": "A", "translated_text": "Б", "bbox": [0, 0, 10, 10]}]})

            def fail(*a, **k):
                raise AssertionError("queue must not be used for a cache hit")

            server.enqueue_translate = fail
            try:
                out = server.translate_page(b64, "en", "ru", regions=True)
            finally:
                server.CACHE_DIR, server.enqueue_translate = orig
        self.assertTrue(out["cached"])
        self.assertEqual(out["regions"][0]["translated_text"], "Б")


class TestProfile(unittest.TestCase):
    def test_merge_and_context(self):
        import tempfile
        from pathlib import Path
        orig = server.PROFILES_DIR
        with tempfile.TemporaryDirectory() as d:
            server.PROFILES_DIR = Path(d)
            try:
                profile = server.load_profile("s1")
                analysis = {
                    "page_summary": "Герой говорит о компании.",
                    "glossary": {"Fantasy": "компания Fantasy"},
                    "characters": [{"name": "Jin Dojun", "gender": "male", "role": "сын", "speech": "на вы"}],
                    "speakers": ["Jin Dojun"],
                }
                server.merge_profile("s1", profile, analysis, 0)
                loaded = server.load_profile("s1")
                self.assertEqual(loaded["glossary"]["Fantasy"], "компания Fantasy")
                self.assertEqual(loaded["characters"][0]["gender"], "male")
                ctx = server.format_profile_context(loaded, 1)
                self.assertIn("Fantasy", ctx)
                self.assertIn("Jin Dojun", ctx)
                self.assertIn("Герой говорит", ctx)
                # own page summary must not be included as previous context
                self.assertNotIn("Герой говорит", server.format_profile_context(loaded, 0))
            finally:
                server.PROFILES_DIR = orig

    def test_speakers_normalization(self):
        self.assertEqual(server.normalized_speakers({"speakers": ["A", None, "unknown"]}, 3), ["A", None, None])
        self.assertIsNone(server.normalized_speakers({"speakers": ["A"]}, 3))


if __name__ == "__main__":
    unittest.main()
