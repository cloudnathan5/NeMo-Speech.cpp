// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "synthesizer.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "audio_resampler.h"
#include "tts/preproc/text_normalizer.h"

namespace nemo_speech::tts {
namespace {

std::string
lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return value;
}

template <typename T>
std::string
join(const std::vector<T>& values, const char* separator) {
    std::ostringstream out;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0)
            out << separator;
        out << values[i];
    }
    return out.str();
}

void
add_preparation_timing(MagpieSynthesisStats& stats, const PreparedSynthesis& request) {
    stats.tokenizer_ms = request.tokenizer_ms;
    const double preparation_ms = request.normalizer_ms + request.tokenizer_ms;
    stats.elapsed_s += preparation_ms / 1000.0;
    stats.rtf = stats.audio_s > 0.0 ? stats.elapsed_s / stats.audio_s : 0.0;
    stats.rtfx = stats.elapsed_s > 0.0 ? stats.audio_s / stats.elapsed_s : 0.0;
    stats.e2e_ttfa_ms += preparation_ms;
    stats.ttfa_ms = stats.e2e_ttfa_ms;
    stats.e2e_rtfx = stats.rtfx;
}

// Monotonic best path through the decoder's text attention: one text token per decoder step,
// never moving backwards and advancing at most kMaxAdvance tokens per step. Returns the
// absolute token index per step (-1 for steps without attention, e.g. inserted silence).
std::vector<int>
attention_token_path(const MagpieSynthesisStats& stats) {
    constexpr int kMaxAdvance = 4;
    constexpr float kFloor = 1e-6f;
    constexpr float kLongJumpPenalty = 8.0f;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const size_t n_steps = stats.align_scores.size();
    std::vector<int> path(n_steps, -1);

    struct Column {
        size_t step = 0;
        int offset = 0;
        std::vector<float> score;
        std::vector<int> back;  // absolute token index of the previous column's state
    };
    std::vector<Column> columns;
    for (size_t s = 0; s < n_steps; ++s) {
        const auto& scores = stats.align_scores[s];
        if (scores.empty())
            continue;
        Column col;
        col.step = s;
        col.offset = s < stats.align_text_offset.size() ? stats.align_text_offset[s] : 0;
        const int len = static_cast<int>(scores.size());
        col.score.assign((size_t)len, neg_inf);
        col.back.assign((size_t)len, -1);
        if (columns.empty()) {
            for (int j = 0; j < len; ++j)
                col.score[(size_t)j] = std::log(std::max(scores[(size_t)j], kFloor));
        } else {
            const Column& prev = columns.back();
            const int prev_len = static_cast<int>(prev.score.size());
            // best previous state at or below each absolute index (prefix max)
            std::vector<float> prefix_best((size_t)prev_len, neg_inf);
            std::vector<int> prefix_arg((size_t)prev_len, -1);
            for (int i = 0; i < prev_len; ++i) {
                const bool take = i == 0 || prev.score[(size_t)i] > prefix_best[(size_t)i - 1];
                prefix_best[(size_t)i] = take ? prev.score[(size_t)i] : prefix_best[(size_t)i - 1];
                prefix_arg[(size_t)i] = take ? i : prefix_arg[(size_t)i - 1];
            }
            for (int j = 0; j < len; ++j) {
                const int abs_j = col.offset + j;
                float best = neg_inf;
                int best_abs = -1;
                for (int d = 0; d <= kMaxAdvance; ++d) {
                    const int i = abs_j - d - prev.offset;
                    if (i < 0 || i >= prev_len)
                        continue;
                    if (prev.score[(size_t)i] > best) {
                        best = prev.score[(size_t)i];
                        best_abs = prev.offset + i;
                    }
                }
                if (best_abs < 0) {
                    // window moved (longform): allow a longer forward jump at a cost
                    const int i = std::min(abs_j - prev.offset, prev_len - 1);
                    if (i >= 0 && prefix_arg[(size_t)i] >= 0) {
                        best = prefix_best[(size_t)i] - kLongJumpPenalty;
                        best_abs = prev.offset + prefix_arg[(size_t)i];
                    }
                }
                if (best_abs < 0)
                    continue;
                col.score[(size_t)j] = best + std::log(std::max(scores[(size_t)j], kFloor));
                col.back[(size_t)j] = best_abs;
            }
        }
        columns.push_back(std::move(col));
    }
    if (columns.empty())
        return path;

    // backtrack from the best final state
    const Column& last = columns.back();
    int state_abs = -1;
    float best = -std::numeric_limits<float>::infinity();
    for (size_t j = 0; j < last.score.size(); ++j) {
        if (last.score[j] > best) {
            best = last.score[j];
            state_abs = last.offset + static_cast<int>(j);
        }
    }
    for (size_t c = columns.size(); c-- > 0;) {
        const Column& col = columns[c];
        path[col.step] = state_abs;
        const int j = state_abs - col.offset;
        if (j < 0 || j >= static_cast<int>(col.back.size()))
            break;
        state_abs = col.back[(size_t)j];
        if (state_abs < 0 && c > 0)
            break;
    }
    return path;
}

int
env_int(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (!value || !*value)
        return fallback;
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    return end && *end == '\0' ? static_cast<int>(parsed) : fallback;
}

// Pauses (runs of quiet hops at least min_s long) as [start, end) in seconds.
std::vector<std::pair<double, double>>
find_pauses(const std::vector<float>& hop_db, double hop_s, float floor_db, double min_s) {
    std::vector<std::pair<double, double>> pauses;
    if (hop_db.empty() || hop_s <= 0.0)
        return pauses;
    std::vector<float> sorted(hop_db);
    const size_t p95 = std::min(sorted.size() - 1, (size_t)(0.95 * (double)(sorted.size() - 1)));
    std::nth_element(sorted.begin(), sorted.begin() + (long)p95, sorted.end());
    const float threshold = sorted[p95] + floor_db;
    size_t i = 0;
    while (i < hop_db.size()) {
        if (hop_db[i] > threshold) {
            ++i;
            continue;
        }
        size_t j = i;
        while (j < hop_db.size() && hop_db[j] <= threshold) ++j;
        if ((double)(j - i) * hop_s >= min_s)
            pauses.emplace_back((double)i * hop_s, (double)j * hop_s);
        i = j;
    }
    return pauses;
}

// The pause a word really starts after, if any: one the word starts inside; one that begins early
// in the word (within half its span, at least 0.1 s) and lasts >= 0.25 s; or, for a word the path
// gave no frames, one that begins within 0.3 s of it and lasts >= 0.25 s.
const std::pair<double, double>*
pause_before_word(double b, double e, const std::vector<std::pair<double, double>>& pauses) {
    constexpr double kEarlyFraction = 0.5;
    constexpr double kMinEarly = 0.1;
    constexpr double kMinPause = 0.25;
    constexpr double kZeroLengthLookahead = 0.3;
    for (const auto& p : pauses) {
        if (p.second <= b)
            continue;
        if (p.first <= b)
            return &p;
        const double span = e - b;
        const double length = p.second - p.first;
        if (span <= 1e-9)
            return p.first - b <= kZeroLengthLookahead && length >= kMinPause ? &p : nullptr;
        if (p.first >= e)
            return nullptr;
        return length >= kMinPause && p.first - b <= std::max(kMinEarly, kEarlyFraction * span)
                   ? &p
                   : nullptr;
    }
    return nullptr;
}

// A word that starts in (or just before) a pause really starts when speech resumes. Words
// squeezed past the resumption share the speech up to the next word whose end lies after it,
// by token count.
void
snap_words_to_speech(
    std::vector<WordTiming>& words, const std::vector<int>& token_counts,
    const std::vector<std::pair<double, double>>& pauses) {
    size_t i = 0;
    while (i < words.size()) {
        const auto* pause = pause_before_word(words[i].start, words[i].end, pauses);
        if (!pause) {
            ++i;
            continue;
        }
        const double onset = pause->second;
        size_t k = i;
        while (k < words.size() && words[k].end <= onset + 0.02) ++k;
        if (k >= words.size()) {
            ++i;
            continue;
        }
        const double end_k = words[k].end;
        double total = 0.0;
        for (size_t j = i; j <= k; ++j) total += std::max(token_counts[j], 1);
        double t = onset;
        for (size_t j = i; j <= k; ++j) {
            const double d = (end_k - onset) * std::max(token_counts[j], 1) / total;
            words[j].start = t;
            words[j].end = t + d;
            t += d;
        }
        i = k + 1;
    }
}

}  // namespace

// Word timing from Magpie's decoder attention:
//  1. a monotonic path through the per-step text attention picks one token per decoder step;
//  2. the attention runs ahead of the audio it produces by a near-constant ~6 codec frames
//     (~280 ms), so each audio frame takes the token attended `lead` frames earlier;
//  3. during a pause the attention moves on to the next word before speech resumes, so a word
//     that starts in (or just before) a measured pause is moved to the pause end.
// Measured against wav2vec2 CTC forced alignment over 42 utterances / 689 words (5 voices,
// single sentences and multi-chunk paragraphs): start MAE ~64 ms, end MAE ~70 ms, 84% of starts
// within 100 ms.
// Tuning: NEMO_SPEECH_TTS_ALIGN=pointer (greedy prior position instead of the path),
// NEMO_SPEECH_TTS_ALIGN_LEAD_FRAMES (default 6), NEMO_SPEECH_TTS_ALIGN_PAUSES=0 (no step 3).
std::vector<WordTiming>
align_words_from_attention(
    const MagpieSynthesisStats& stats, const std::vector<std::string>& words,
    const std::vector<int32_t>& token_words, const std::vector<float>& hop_db, double hop_s) {
    std::vector<WordTiming> out;
    if (words.empty() || stats.samples_per_frame <= 0 || stats.codec_sample_rate <= 0)
        return out;
    const size_t n_steps = stats.align_frames.size();
    if (stats.align_scores.size() != n_steps || stats.align_pointer.size() != n_steps)
        return out;

    const char* method = std::getenv("NEMO_SPEECH_TTS_ALIGN");
    std::vector<int> path;
    if (method && std::string(method) == "pointer") {
        path.assign(stats.align_pointer.begin(), stats.align_pointer.end());
        for (size_t s = 0; s < n_steps; ++s)
            if (stats.align_scores[s].empty())
                path[s] = -1;  // inserted silence
    } else {
        path = attention_token_path(stats);
    }
    const int lead = std::max(0, env_int("NEMO_SPEECH_TTS_ALIGN_LEAD_FRAMES", 6));

    // attention token per emitted frame; inserted silence splits segments
    std::vector<int> attention;
    std::vector<bool> silence;
    for (size_t s = 0; s < n_steps; ++s) {
        const int frames = std::max(0, static_cast<int>(stats.align_frames[s]));
        const bool is_silence = stats.align_scores[s].empty();
        attention.insert(attention.end(), (size_t)frames, is_silence ? -1 : path[s]);
        silence.insert(silence.end(), (size_t)frames, is_silence);
    }
    const size_t n_frames = attention.size();
    std::vector<int> frame_token(n_frames, -1);
    int previous_last = -1;  // last attended token of the previous segment
    size_t a = 0;
    while (a < n_frames) {
        if (silence[a]) {
            ++a;
            continue;
        }
        size_t b = a;
        while (b < n_frames && !silence[b]) ++b;
        int first_token = -1;
        for (size_t f = a; f < b && first_token < 0; ++f) first_token = attention[f];
        const int ramp_from = previous_last + 1;
        for (size_t f = a; f < b; ++f) {
            if (f >= a + (size_t)lead) {
                frame_token[f] = attention[f - (size_t)lead];
            } else if (first_token >= 0) {
                // before the first attention lands: walk from the segment's first token
                const double u = lead > 0 ? (double)(f - a) / lead : 1.0;
                frame_token[f] = ramp_from + (int)std::lround((first_token - ramp_from) * u);
            }
        }
        for (size_t f = b; f-- > a;) {
            if (attention[f] >= 0) {
                previous_last = attention[f];
                break;
            }
        }
        a = b;
    }

    const double seconds_per_frame =
        static_cast<double>(stats.samples_per_frame) / stats.codec_sample_rate;
    std::vector<long long> first(words.size(), -1);
    std::vector<long long> last_end(words.size(), -1);
    for (size_t f = 0; f < n_frames; ++f) {
        const int token = frame_token[f];
        if (token < 0 || token >= static_cast<int>(token_words.size()))
            continue;
        const int w = token_words[(size_t)token];
        if (w < 0 || w >= static_cast<int>(words.size()))
            continue;
        if (first[(size_t)w] < 0)
            first[(size_t)w] = (long long)f;
        last_end[(size_t)w] = (long long)f + 1;
    }

    // Keep words ordered and non-overlapping; a word the path skipped gets a zero-length slot
    // at the end of the previous word.
    out.resize(words.size());
    long long cursor = 0;
    for (size_t w = 0; w < words.size(); ++w) {
        long long b = first[w];
        long long e = last_end[w];
        if (b < 0) {
            b = e = cursor;
        }
        b = std::max(b, cursor);
        e = std::max(e, b);
        out[w].word = words[w];
        out[w].start = b * seconds_per_frame;
        out[w].end = e * seconds_per_frame;
        cursor = e;
    }

    if (env_int("NEMO_SPEECH_TTS_ALIGN_PAUSES", 1) != 0 && !hop_db.empty()) {
        std::vector<int> token_counts(words.size(), 0);
        for (int32_t w : token_words)
            if (w >= 0 && w < static_cast<int32_t>(words.size()))
                ++token_counts[(size_t)w];
        snap_words_to_speech(out, token_counts, find_pauses(hop_db, hop_s, -25.0f, 0.12));
    }
    return out;
}

struct Synthesizer::Impl {
    explicit Impl(SynthesizerConfig config)
        : default_language_code(
              config.default_language_code.empty() ? "en-US"
                                                   : std::move(config.default_language_code)),
          default_voice_name(std::move(config.default_voice_name)),
          default_speaker(config.runtime.speaker), runtime(std::move(config.runtime)),
          text_normalizer(std::move(config.text_normalizer_model_dir)) {
        if (!config.tokenizer_model_dir.empty()) {
            tokenizer = std::make_unique<MagpieNativeTokenizer>(
                std::move(config.tokenizer_model_dir), config.tokenizer);
            if (tokenizer->profile_id() != runtime.tokenizer_profile() ||
                tokenizer->text_vocab_size() != runtime.text_vocab_size()) {
                throw std::invalid_argument(
                    "Magpie model/tokenizer mismatch: GGUF requires tokenizer profile '" +
                    runtime.tokenizer_profile() + "' with text vocabulary " +
                    std::to_string(runtime.text_vocab_size()) + ", but tokenizer directory is '" +
                    tokenizer->profile_id() + "' with text vocabulary " +
                    std::to_string(tokenizer->text_vocab_size()));
            }
        }
    }

    std::string default_language_code;
    std::string default_voice_name;
    int default_speaker = 0;
    MagpieTtsRuntime runtime;
    std::unique_ptr<MagpieNativeTokenizer> tokenizer;
    preproc::TextNormalizer text_normalizer;
};

Synthesizer::Synthesizer(SynthesizerConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {
    if (!impl_->default_voice_name.empty())
        impl_->default_speaker = resolve_speaker(impl_->default_voice_name);
    if (impl_->default_speaker < 0 || impl_->default_speaker >= impl_->runtime.speaker_count()) {
        throw std::invalid_argument(
            "default speaker " + std::to_string(impl_->default_speaker) + " must be in [0, " +
            std::to_string(impl_->runtime.speaker_count() - 1) + "]");
    }
}

Synthesizer::~Synthesizer() = default;

int
Synthesizer::resolve_speaker(const std::string& voice_name) const {
    if (voice_name.empty())
        return impl_->default_speaker;

    size_t consumed = 0;
    try {
        const int value = std::stoi(voice_name, &consumed);
        if (consumed == voice_name.size()) {
            if (value >= 0 && value < impl_->runtime.speaker_count())
                return value;
            throw std::invalid_argument("voice speaker index is outside the model speaker range");
        }
    }
    catch (const std::invalid_argument&) {
        if (consumed == voice_name.size())
            throw;
    }
    catch (const std::out_of_range&) {
        throw std::invalid_argument("voice speaker index is outside the model speaker range");
    }

    std::string wanted = lower_ascii(voice_name);
    const std::string model_prefix = lower_ascii(impl_->runtime.model_name()) + ".";
    if (wanted.rfind(model_prefix, 0) == 0)
        wanted.erase(0, model_prefix.size());
    const auto& names = impl_->runtime.speaker_names();
    for (size_t i = 0; i < names.size(); ++i) {
        if (lower_ascii(names[i]) == wanted)
            return static_cast<int>(i);
    }
    throw std::invalid_argument("unknown voice_name '" + voice_name + "'");
}

PreparedSynthesis
Synthesizer::prepare(const SynthesisRequest& request) const {
    if (request.text.empty())
        throw std::invalid_argument("text is required");
    if (!impl_->tokenizer) {
        throw std::invalid_argument("text synthesis requires a tokenizer model directory");
    }
    const int output_rate =
        request.output_sample_rate == 0 ? sample_rate() : request.output_sample_rate;
    if (output_rate < 8000 || output_rate > sample_rate()) {
        throw std::invalid_argument(
            "output sample rate must be between 8000 and the model rate (" +
            std::to_string(sample_rate()) + ") Hz, or be 0 (auto)");
    }

    PreparedSynthesis prepared;
    prepared.metadata.original_text = request.text;
    prepared.metadata.language_code =
        request.language_code.empty() ? impl_->default_language_code : request.language_code;
    prepared.metadata.sample_rate = output_rate;
    prepared.options = request.options;
    if (prepared.options.speaker < 0) {
        prepared.options.speaker = resolve_speaker(
            request.voice_name.empty() ? impl_->default_voice_name : request.voice_name);
    }
    if (prepared.options.speaker < 0 || prepared.options.speaker >= speaker_count())
        throw std::invalid_argument("speaker is outside the model speaker range");
    prepared.metadata.speaker = prepared.options.speaker;

    const auto tokenizer_start = std::chrono::steady_clock::now();
    const auto tokenized = impl_->tokenizer->tokenize(
        request.text, prepared.metadata.language_code,
        [&](const std::string& chunk, bool is_final) {
            const auto normalizer_start = std::chrono::steady_clock::now();
            std::string normalized =
                impl_->text_normalizer.normalize(chunk, prepared.metadata.language_code);
            prepared.normalizer_ms += std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - normalizer_start)
                                          .count();
            if (is_final) {
                normalized =
                    ensure_terminal_punctuation(normalized, prepared.metadata.language_code);
            }
            return normalized;
        });
    const double total_preparation_ms = std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - tokenizer_start)
                                            .count();
    prepared.tokenizer_ms = std::max(0.0, total_preparation_ms - prepared.normalizer_ms);
    prepared.metadata.language_code = tokenized.language;
    prepared.metadata.tokenizer_name = tokenized.tokenizer_name;
    prepared.tokens = tokenized.tokens;
    prepared.token_chunks.reserve(tokenized.chunks.size());
    std::vector<std::string> processed_chunks;
    processed_chunks.reserve(tokenized.chunks.size());
    for (const auto& chunk : tokenized.chunks) {
        prepared.token_chunks.push_back(chunk.tokens);
        processed_chunks.push_back(chunk.text);
        const bool has_words = !chunk.words.empty() && chunk.word_ids.size() == chunk.tokens.size();
        const int32_t word_base = static_cast<int32_t>(prepared.words.size());
        for (size_t t = 0; t < chunk.tokens.size(); ++t) {
            const int32_t local = has_words ? chunk.word_ids[t] : -1;
            prepared.token_words.push_back(
                local >= 0 && local < static_cast<int32_t>(chunk.words.size()) ? word_base + local
                                                                               : -1);
        }
        if (has_words)
            prepared.words.insert(prepared.words.end(), chunk.words.begin(), chunk.words.end());
    }
    prepared.metadata.processed_text = join(processed_chunks, " ");
    if (processed_chunks.empty() && !prepared.tokens.empty())
        prepared.metadata.processed_text = join(prepared.tokens, " ");
    if (prepared.token_chunks.empty() && !prepared.tokens.empty())
        prepared.token_chunks.push_back(prepared.tokens);
    if (prepared.token_chunks.empty())
        throw std::invalid_argument("tokenizer produced no text tokens");
    prepared.metadata.token_count = prepared.tokens.size();
    prepared.metadata.chunk_count = prepared.token_chunks.size();
    return prepared;
}

SynthesisResult
Synthesizer::synthesize(const PreparedSynthesis& request, const PcmCallback& callback) {
    SynthesisResult result;
    result.metadata = request.metadata;
    const int output_rate = request.metadata.sample_rate;
    const bool resample = output_rate != sample_rate();
    std::unique_ptr<audio::Pcm16Resampler> resampler;
    if (resample)
        resampler = std::make_unique<audio::Pcm16Resampler>(sample_rate(), output_rate);

    auto emit = [&](const std::string& pcm) {
        result.output_samples += pcm.size() / 2;
        if (pcm.empty() || !callback)
            return true;
        if (!callback(result.metadata, pcm)) {
            result.cancelled = true;
            return false;
        }
        return true;
    };
    // Energy per 256-sample hop of the model-rate audio, for pause detection in word timing.
    constexpr size_t kHop = 256;
    const bool want_words = !request.words.empty();
    std::vector<float> hop_db;
    double hop_energy = 0.0;
    size_t hop_fill = 0;
    auto measure = [&](const std::string& pcm) {
        for (size_t i = 0; i + 1 < pcm.size(); i += 2) {
            const auto low = static_cast<uint8_t>(pcm[i]);
            const auto high = static_cast<uint8_t>(pcm[i + 1]);
            const double v = static_cast<int16_t>(
                                 static_cast<uint16_t>(low) | (static_cast<uint16_t>(high) << 8)) /
                             32768.0;
            hop_energy += v * v;
            if (++hop_fill == kHop) {
                hop_db.push_back(static_cast<float>(10.0 * std::log10(hop_energy / kHop + 1e-10)));
                hop_energy = 0.0;
                hop_fill = 0;
            }
        }
    };
    auto process = [&](const std::string& pcm) {
        if (want_words)
            measure(pcm);
        if (!resampler)
            return emit(pcm);
        std::vector<uint8_t> converted;
        resampler->process(reinterpret_cast<const uint8_t*>(pcm.data()), pcm.size(), &converted);
        if (converted.empty())
            return true;
        return emit(std::string(reinterpret_cast<const char*>(converted.data()), converted.size()));
    };

    result.stats = impl_->runtime.synthesize(request.token_chunks, request.options, process);
    if (!result.cancelled && resampler) {
        std::vector<uint8_t> tail;
        resampler->finish(&tail);
        if (!tail.empty()) {
            emit(std::string(reinterpret_cast<const char*>(tail.data()), tail.size()));
        }
    }
    add_preparation_timing(result.stats, request);
    result.stats.sample_rate = output_rate;
    result.stats.samples_written = result.output_samples;
    result.stats.audio_s =
        output_rate > 0 ? static_cast<double>(result.output_samples) / output_rate : 0.0;
    result.stats.rtf =
        result.stats.audio_s > 0.0 ? result.stats.elapsed_s / result.stats.audio_s : 0.0;
    result.stats.rtfx =
        result.stats.elapsed_s > 0.0 ? result.stats.audio_s / result.stats.elapsed_s : 0.0;
    result.stats.e2e_rtfx = result.stats.rtfx;
    if (!request.words.empty() && request.token_words.size() == request.metadata.token_count) {
        result.words = align_words_from_attention(
            result.stats, request.words, request.token_words, hop_db,
            sample_rate() > 0 ? static_cast<double>(kHop) / sample_rate() : 0.0);
        result.token_words = request.token_words;
    }
    return result;
}

SynthesisResult
Synthesizer::synthesize(const SynthesisRequest& request, const PcmCallback& callback) {
    return synthesize(prepare(request), callback);
}

SynthesisResult
Synthesizer::synthesize_tokens(
    const std::vector<int32_t>& tokens, const MagpieSynthesisOptions& options,
    int output_sample_rate, const PcmCallback& callback) {
    if (tokens.empty())
        throw std::invalid_argument("text token list is empty");
    const int output_rate = output_sample_rate == 0 ? sample_rate() : output_sample_rate;
    if (output_rate < 8000 || output_rate > sample_rate()) {
        throw std::invalid_argument(
            "output sample rate must be between 8000 and the model rate (" +
            std::to_string(sample_rate()) + ") Hz, or be 0 (auto)");
    }
    PreparedSynthesis prepared;
    prepared.tokens = tokens;
    prepared.token_chunks.push_back(tokens);
    prepared.options = options;
    if (prepared.options.speaker < 0)
        prepared.options.speaker = impl_->default_speaker;
    if (prepared.options.speaker < 0 || prepared.options.speaker >= speaker_count())
        throw std::invalid_argument("speaker is outside the model speaker range");
    prepared.metadata.processed_text = join(tokens, " ");
    prepared.metadata.tokenizer_name = "pretokenized";
    prepared.metadata.speaker = prepared.options.speaker;
    prepared.metadata.sample_rate = output_rate;
    prepared.metadata.token_count = tokens.size();
    prepared.metadata.chunk_count = 1;
    return synthesize(prepared, callback);
}

SynthesisResult
Synthesizer::warmup(const std::string& text, int steps) {
    if (text.empty())
        return {};
    SynthesisRequest request;
    request.text = text;
    request.language_code = impl_->default_language_code;
    request.options.speaker = impl_->default_speaker;
    request.options.steps = steps;
    return synthesize(request);
}

int
Synthesizer::sample_rate() const {
    return impl_->runtime.sample_rate();
}

int
Synthesizer::speaker_count() const {
    return impl_->runtime.speaker_count();
}

const std::vector<std::string>&
Synthesizer::speaker_names() const {
    return impl_->runtime.speaker_names();
}

std::vector<std::string>
Synthesizer::supported_language_codes() const {
    return impl_->tokenizer ? impl_->tokenizer->supported_language_codes()
                            : std::vector<std::string>{};
}

const std::string&
Synthesizer::model_name() const {
    return impl_->runtime.model_name();
}

const std::string&
Synthesizer::default_language_code() const {
    return impl_->default_language_code;
}

int
Synthesizer::default_speaker() const {
    return impl_->default_speaker;
}

bool
Synthesizer::text_normalization_enabled() const {
    return impl_->text_normalizer.enabled();
}

}  // namespace nemo_speech::tts
