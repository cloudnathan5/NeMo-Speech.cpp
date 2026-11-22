// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "tts/synthesizer.h"

namespace {

using nemo_speech::tts::align_words_from_attention;
using nemo_speech::tts::MagpieSynthesisStats;
using nemo_speech::tts::WordTiming;

void
check(bool condition, const char* description) {
    if (condition) {
        return;
    }
    std::cerr << "FAIL: " << description << "\n";
    std::exit(1);
}

void
check_near(double actual, double expected, double tol, const char* description) {
    if (std::abs(actual - expected) <= tol) {
        return;
    }
    std::cerr << "FAIL: " << description << "\nexpected: " << expected << " (+/- " << tol
              << ")\nactual:   " << actual << "\n";
    std::exit(1);
}

MagpieSynthesisStats
make_base_stats(int samples_per_frame = 1024, int codec_sample_rate = 22050) {
    MagpieSynthesisStats stats;
    stats.samples_per_frame = samples_per_frame;
    stats.codec_sample_rate = codec_sample_rate;
    return stats;
}

void
push_step(
    MagpieSynthesisStats& stats, int frames, int offset, int peak_local, int window_len,
    float peak_score = 0.9f, float bg_score = 0.01f) {
    stats.align_frames.push_back(frames);
    stats.align_text_offset.push_back(offset);
    stats.align_pointer.push_back(offset + peak_local);
    std::vector<float> scores((size_t)window_len, bg_score);
    if (peak_local >= 0 && peak_local < window_len) {
        scores[(size_t)peak_local] = peak_score;
    }
    stats.align_scores.push_back(std::move(scores));
}

void
push_silence(MagpieSynthesisStats& stats, int frames) {
    stats.align_frames.push_back(frames);
    stats.align_text_offset.push_back(0);
    stats.align_pointer.push_back(-1);
    stats.align_scores.emplace_back();
}

void
test_invalid_and_empty_inputs() {
    MagpieSynthesisStats stats = make_base_stats();
    check(align_words_from_attention(stats, {}, {}).empty(), "empty words returns empty");

    MagpieSynthesisStats zero_rate = make_base_stats(1024, 0);
    check(
        align_words_from_attention(zero_rate, {"hello"}, {0}).empty(),
        "zero codec_sample_rate returns empty");

    MagpieSynthesisStats mismatched = make_base_stats();
    mismatched.align_frames = {2};
    mismatched.align_pointer = {0};
    // align_scores left empty -> size mismatch
    check(
        align_words_from_attention(mismatched, {"hello"}, {0}).empty(),
        "mismatched align vector sizes returns empty");
}

void
test_basic_monotonic_alignment_and_lead() {
    // 3 words, 2 tokens each, separated by space (-1):
    // token idx: 0,1 -> w0 | 2 -> space | 3,4 -> w1 | 5 -> space | 6,7 -> w2
    const std::vector<std::string> words = {"hello", "world", "today"};
    const std::vector<int32_t> token_words = {0, 0, -1, 1, 1, -1, 2, 2};
    const int vocab_len = static_cast<int>(token_words.size());

    // 1000 samples / 10000 Hz => 0.1 s per frame, 2 frames per step => 0.2 s per step.
    MagpieSynthesisStats stats = make_base_stats(1000, 10000);
    const std::vector<int> attended = {0, 1, 1, 3, 4, 4, 6, 7, 7, 7, 7, 7};
    for (int tok : attended) {
        push_step(stats, 2, 0, tok, vocab_len);
    }

    const auto timed = align_words_from_attention(stats, words, token_words);
    check(timed.size() == 3, "three words returned");
    for (size_t i = 0; i < timed.size(); ++i) {
        check(timed[i].word == words[i], "word text preserved");
        check(timed[i].start <= timed[i].end, "word start <= end");
        if (i > 0) {
            check(timed[i - 1].end <= timed[i].start + 1e-9, "words are non-overlapping");
        }
    }
    // With default 6-frame lead (0.6 s), word 1 (attended starting at step 3 = frame 6)
    // lands at frame 6 + 6 = 12 (1.2 s).
    check_near(timed[1].start, 1.2, 0.05, "word 1 shifted by 6-frame lead");
    check(timed[2].start > timed[1].start, "word 2 starts after word 1");
    check(timed[2].end <= 2.4 + 1e-9, "word 2 ends within total audio duration");
}

void
test_viterbi_rejects_backward_attention_spike() {
    const std::vector<std::string> words = {"alpha", "beta", "gamma"};
    const std::vector<int32_t> token_words = {0, 1, 2};

    MagpieSynthesisStats stats = make_base_stats(1000, 10000);
    // Clean progression 0 -> 1 -> 2, with a single noisy backward spike back to token 0
    // in the middle of word 2 (step 7).
    const std::vector<int> peaks = {0, 0, 1, 1, 1, 2, 2, 0, 2, 2, 2, 2};
    for (int p : peaks) {
        push_step(stats, 2, 0, p, 3, 0.95f, 0.02f);
    }

    const auto timed = align_words_from_attention(stats, words, token_words);
    check(timed.size() == 3, "all three words timed despite backward spike");
    check(timed[0].end <= timed[1].start + 1e-9, "alpha before beta");
    check(timed[1].end <= timed[2].start + 1e-9, "beta before gamma");
    check(timed[2].end > timed[2].start, "gamma has non-zero duration");
}

void
test_skipped_word_gets_zero_length_slot() {
    const std::vector<std::string> words = {"first", "skipped", "last"};
    const std::vector<int32_t> token_words = {0, 1, 2};

    MagpieSynthesisStats stats = make_base_stats(1000, 10000);
    // Attention stays on 0 then jumps to 2 (skipping 1).
    const std::vector<int> peaks = {0, 0, 0, 0, 2, 2, 2, 2, 2, 2};
    for (int p : peaks) {
        push_step(stats, 2, 0, p, 3, 0.98f, 0.001f);
    }

    const auto timed = align_words_from_attention(stats, words, token_words);
    check(timed.size() == 3, "three words returned when middle word skipped");
    check_near(timed[1].start, timed[0].end, 1e-9, "skipped word starts at previous end");
    check_near(timed[1].end, timed[1].start, 1e-9, "skipped word has zero length");
    check(timed[2].start >= timed[1].end - 1e-9, "last word starts at or after skipped slot");
}

void
test_windowed_longform_with_inserted_silence() {
    // Two chunks: chunk 0 covers tokens [0..2), chunk 1 covers tokens [2..4) with offset=2.
    const std::vector<std::string> words = {"one", "two", "three", "four"};
    const std::vector<int32_t> token_words = {0, 1, 2, 3};

    MagpieSynthesisStats stats = make_base_stats(1000, 10000);  // 0.1 s/frame
    // Chunk 0: 6 steps (12 frames = 1.2 s)
    for (int s = 0; s < 3; ++s) push_step(stats, 2, 0, 0, 2);
    for (int s = 0; s < 3; ++s) push_step(stats, 2, 0, 1, 2);
    // Inserted silence: 4 frames (0.4 s), from 1.2 s to 1.6 s
    push_silence(stats, 4);
    // Chunk 1: 8 steps (16 frames = 1.6 s), offset = 2
    for (int s = 0; s < 4; ++s) push_step(stats, 2, 2, 0, 2);
    for (int s = 0; s < 4; ++s) push_step(stats, 2, 2, 1, 2);

    const auto timed = align_words_from_attention(stats, words, token_words);
    check(timed.size() == 4, "four words across two chunks");
    for (size_t i = 1; i < timed.size(); ++i) {
        check(timed[i - 1].end <= timed[i].start + 1e-9, "chunked words stay monotonic");
    }
    // Chunk 1 starts at frame 16 (1.6 s).
    check(timed[2].start >= 1.6 - 1e-9, "second chunk starts after inserted silence");
}

void
test_pause_snapping_moves_early_word_to_speech_onset() {
    const std::vector<std::string> words = {"wait", "now"};
    const std::vector<int32_t> token_words = {0, 1};

    // 0.1 s per frame, 2 frames per step => 0.2 s/step, 12 steps => 2.4 s total.
    MagpieSynthesisStats stats = make_base_stats(1000, 10000);
    // Attention moves to word 1 early (at step 2 = frame 4), so with 6-frame lead word 1
    // lands at frame 10 (1.0 s).
    for (int s = 0; s < 2; ++s) push_step(stats, 2, 0, 0, 2);
    for (int s = 0; s < 10; ++s) push_step(stats, 2, 0, 1, 2);

    // Build hop_db at 0.02 s/hop (120 hops = 2.4 s):
    // speech (-5 dB) from 0.0 to 0.8 s, pause (-45 dB) from 0.8 to 1.4 s, speech (-5 dB) 1.4 to 2.4
    // s.
    const double hop_s = 0.02;
    std::vector<float> hop_db(120, -5.0f);
    for (size_t h = 40; h < 70; ++h) {
        hop_db[h] = -45.0f;  // 0.80 s .. 1.40 s pause (0.60 s long)
    }

    const auto without_pauses = align_words_from_attention(stats, words, token_words);
    const auto with_pauses = align_words_from_attention(stats, words, token_words, hop_db, hop_s);

    check(without_pauses.size() == 2 && with_pauses.size() == 2, "both runs return two words");
    check(without_pauses[1].start < 1.2, "without pause snapping word 1 starts inside pause");
    check_near(with_pauses[1].start, 1.4, 0.05, "pause snapping moves word 1 to speech resumption");
    check(with_pauses[1].end > with_pauses[1].start, "snapped word retains positive duration");
}

}  // namespace

int
main() {
    test_invalid_and_empty_inputs();
    test_basic_monotonic_alignment_and_lead();
    test_viterbi_rejects_backward_attention_spike();
    test_skipped_word_gets_zero_length_slot();
    test_windowed_longform_with_inserted_silence();
    test_pause_snapping_moves_early_word_to_speech_onset();
    return 0;
}
