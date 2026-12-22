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


class TestTranslateTextWithStub(unittest.TestCase):
    def test_translates_each_chunk_with_lang_kwargs(self):
        seen = []
        orig = server.chat

        def fake(model, messages, max_tokens=1024, extra=None):
            seen.append((model, messages[0]["content"], extra))
            return "RU:" + messages[0]["content"]

        server.chat = fake
        try:
            out = server.translate_text("Hello. World!", "en", "ru")
        finally:
            server.chat = orig
        self.assertEqual(out, "RU:Hello. World!")
        self.assertEqual(seen[0][2], {"chat_template_kwargs": {"source_lang_code": "en", "target_lang_code": "ru"}})


class TestOcrRegions(unittest.TestCase):
    def test_parses_bbox_and_bbox_2d(self):
        orig = server.chat
        server.chat = lambda *a, **k: ('{"regions":[{"text":"Hi","bbox_2d":[1,2,3,4]},'
                                       '{"text":"bad","bbox":[1,2]}]}')
        try:
            self.assertEqual(server.ocr_regions("AAAA"), [{"text": "Hi", "bbox": [1, 2, 3, 4]}])
        finally:
            server.chat = orig


if __name__ == "__main__":
    unittest.main()
