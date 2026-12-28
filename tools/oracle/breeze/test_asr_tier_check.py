import unittest

import numpy as np

from asr_tier_check import (
    ASR_RATE,
    character_error_rate,
    normalise,
    parse_srt,
    resample_to_16k,
)


class ResampleTest(unittest.TestCase):
    def test_24k_to_16k_is_a_factor_of_one_and_a_half(self):
        # 24 kHz -> 16 kHz is 1.5x.  Decimating by 3 and labelling the result
        # 16 kHz plays the audio twice as fast, the pitch doubles and the
        # recogniser returns nothing -- so the length ratio is pinned here.
        samples = np.zeros(24000, dtype=np.float32)
        resampled = resample_to_16k(24000, samples)
        self.assertEqual(len(resampled), 16000)
        self.assertEqual(ASR_RATE, 16000)

    def test_resample_keeps_the_pitch_of_a_tone(self):
        rate = 24000
        t = np.arange(rate) / rate
        tone = np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
        resampled = resample_to_16k(rate, tone)
        spectrum = np.abs(np.fft.rfft(resampled * np.hanning(len(resampled))))
        frequencies = np.fft.rfftfreq(len(resampled), 1.0 / ASR_RATE)
        self.assertAlmostEqual(float(frequencies[int(np.argmax(spectrum))]), 440.0, delta=2.0)


class SrtTest(unittest.TestCase):
    def test_parses_words_and_timestamps(self):
        srt = (
            "1\n00:00:00,010 --> 00:00:00,400\n你\n\n"
            "2\n00:00:03,280 --> 00:00:03,760\n好\n\n"
        )
        spans = parse_srt(srt)
        self.assertEqual([word for _, _, word in spans], ["你", "好"])
        self.assertEqual(spans[0][0], 10)
        self.assertEqual(spans[1][0], 3280)
        self.assertEqual(spans[1][1], 3760)


class CerTest(unittest.TestCase):
    def test_punctuation_and_spacing_do_not_count(self):
        self.assertEqual(normalise("你好。"), "你好")
        self.assertEqual(normalise(" 你 好 ！"), "你好")

    def test_exact_match_is_zero(self):
        self.assertEqual(character_error_rate("你好。", "你好。"), 0.0)
        self.assertEqual(character_error_rate("你好。", "你好"), 0.0)

    def test_one_substitution_in_a_two_character_reference(self):
        # Documented weakness of a short reference: one wrong character is
        # CER 0.5, which is why the protocol needs a prompt matrix.
        self.assertAlmostEqual(character_error_rate("你好。", "你哦。"), 0.5)

    def test_missing_content_is_penalised(self):
        self.assertAlmostEqual(character_error_rate("你好。", ""), 1.0)


if __name__ == '__main__':
    unittest.main()
