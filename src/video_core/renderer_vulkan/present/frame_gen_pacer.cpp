// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cmath>
#include <utility>

#include "video_core/renderer_vulkan/present/frame_gen_pacer.h"

import common.settings;

namespace Vulkan {

namespace {

using Clock = std::chrono::steady_clock;

constexpr f32 INTERVAL_SMOOTHING = 0.25f;
constexpr f32 MINIMUM_BASE_RATE = 10.0f;
constexpr f32 BURST_CADENCE_RATIO = 3.0f;
constexpr f32 BURST_TARGET_RATIO = 2.0f;
constexpr f32 PROBE_THROUGHPUT_TOLERANCE = 0.95f;
constexpr f32 PROBE_BASE_COLLAPSE_RATIO = 0.70f;
constexpr f32 PROBE_MARGINAL_GAIN = 1.15f;
constexpr f32 TARGET_SATISFIED_RATIO = 0.95f;
constexpr f32 UNLOADED_BASE_RETENTION = 0.90f;
// A generation step must keep at least this much of the base rate it had one step lower
constexpr f32 LOADED_BASE_RETENTION = 0.90f;
constexpr f32 CREDIT_EPSILON = 1.0e-4f;
constexpr u32 MAX_PROBE_FAILURES = 4;

constexpr auto STABILIZATION_DURATION = std::chrono::seconds(1);
constexpr auto PROBE_DURATION = std::chrono::seconds(1);
constexpr auto DEFICIT_DURATION = std::chrono::seconds(1);
constexpr auto PROBE_STEP_DELAY = std::chrono::milliseconds(250);
// While generating, a step is periodically dropped to measure what it costs the base rate
constexpr auto FIRST_DOWN_PROBE_DELAY = std::chrono::seconds(3);
constexpr auto DOWN_PROBE_INTERVAL = std::chrono::seconds(10);

[[nodiscard]] Clock::duration ProbeBackoff(u32 failures) {
    switch (failures) {
    case 1:
        return std::chrono::seconds(5);
    case 2:
        return std::chrono::seconds(15);
    case 3:
        return std::chrono::seconds(30);
    default:
        return std::chrono::seconds(60);
    }
}

// Frames per second shown with this many generations per game frame, within the generation cap
[[nodiscard]] f32 OutputRate(f32 base_rate, size_t generations, f32 target_rate,
                             f32 generated_rate) {
    const f32 generated = std::min(base_rate * static_cast<f32>(generations), generated_rate);
    return std::min(target_rate, base_rate + generated);
}

} // Anonymous namespace

FrameGenPlan FrameGenPacer::Plan(size_t capacity) {
    const size_t ceiling = std::min(capacity, Settings::FrameGenMaxGenerations());
    if (ceiling == 0) {
        Reset();
        return {};
    }

    const Clock::time_point now = Clock::now();
    const size_t previous_generations = std::exchange(issued_generations, 0);
    if (!last_frame) {
        last_frame = now;
        return {};
    }

    const Clock::duration interval = now - *last_frame;
    const f32 interval_seconds = std::chrono::duration<f32>(interval).count();
    last_frame = now;

    if (interval_seconds <= 0.0f) {
        Stabilize(now);
        return {};
    }

    const f32 target_rate = static_cast<f32>(Settings::values.frame_gen_target_rate.GetValue());

    if (smoothed_interval > 0.0f) {
        f32 burst_threshold = BURST_CADENCE_RATIO / smoothed_interval;
        if (target_rate > 0.0f) {
            burst_threshold = std::max(burst_threshold, target_rate * BURST_TARGET_RATIO);
        }
        if (1.0f / interval_seconds > burst_threshold) {
            DeferEvaluations(interval);
            output_credit = 0.0f;
            return {};
        }
    }

    if (interval_seconds > 1.0f / MINIMUM_BASE_RATE) {
        Stabilize(now);
        return {};
    }

    smoothed_interval = smoothed_interval > 0.0f
                            ? smoothed_interval +
                                  (interval_seconds - smoothed_interval) * INTERVAL_SMOOTHING
                            : interval_seconds;

    // Generations are paid from a per-second allowance, so they never exceed the chosen rate
    const f32 generated_rate = static_cast<f32>(Settings::values.frame_gen_generated_rate.GetValue());
    generated_credit =
        std::min(generated_credit + generated_rate * interval_seconds, static_cast<f32>(ceiling));
    const auto afford = [this](size_t wanted) {
        const size_t affordable =
            static_cast<size_t>(std::floor(generated_credit + CREDIT_EPSILON));
        const size_t granted = std::min(wanted, affordable);
        generated_credit = std::max(generated_credit - static_cast<f32>(granted), 0.0f);
        return granted;
    };

    if (previous_generations == 0) {
        const f32 measured = 1.0f / smoothed_interval;
        unloaded_base_rate =
            unloaded_base_rate > 0.0f
                ? unloaded_base_rate + (measured - unloaded_base_rate) * INTERVAL_SMOOTHING
                : measured;
    }

    if (stable_until) {
        if (now < *stable_until) {
            return {};
        }
        stable_until.reset();
    }

    if (target_rate == 0.0f) {
        limit = std::min(Settings::FrameGenGenerations(), ceiling);
        output_credit = 0.0f;
        issued_generations = afford(limit);
        return {.generations = issued_generations, .warm = limit > 0};
    }

    UpdateLimit(now, 1.0f / smoothed_interval, target_rate, generated_rate, ceiling);

    const size_t allowed = std::min(limit, ceiling);
    const f32 desired_outputs = smoothed_interval * target_rate;
    if (allowed == 0 || desired_outputs <= 1.0f) {
        output_credit = 0.0f;
        return {};
    }

    output_credit += desired_outputs;
    const size_t outputs =
        std::max<size_t>(1, static_cast<size_t>(std::floor(output_credit + CREDIT_EPSILON)));
    const size_t wanted = std::min(outputs - 1, allowed);
    const size_t generations = afford(wanted);

    output_credit -= static_cast<f32>(generations + 1);
    if (output_credit < 0.0f) {
        output_credit = 0.0f;
    } else if ((generations == allowed || generations < wanted) && output_credit >= 1.0f) {
        output_credit = std::fmod(output_credit, 1.0f);
    }

    issued_generations = generations;
    return {.generations = generations, .warm = true};
}

void FrameGenPacer::UpdateLimit(Clock::time_point now, f32 base_rate, f32 target_rate,
                                f32 generated_rate, size_t ceiling) {
    limit = std::min(limit, ceiling);

    if (down_probe_until) {
        if (now < *down_probe_until) {
            return;
        }
        down_probe_until.reset();
        next_down_probe = now + DOWN_PROBE_INTERVAL;
        deficit_since.reset();
        output_credit = 0.0f;
        if (limit == 0) {
            // The base rate without any generation: replaces whatever was measured earlier
            unloaded_base_rate = base_rate;
        }
        if (down_probe_loaded_rate < base_rate * LOADED_BASE_RETENTION) {
            // The dropped step cost too much of the game's own frame rate: keep it dropped
            probe_failures = std::min(probe_failures + 1, MAX_PROBE_FAILURES);
            next_probe = now + ProbeBackoff(probe_failures);
            return;
        }
        limit = std::min(down_probe_restore_limit, ceiling);
        return;
    }

    if (limit == 0 || probe_until) {
        next_down_probe.reset();
    } else if (!next_down_probe) {
        next_down_probe = now + FIRST_DOWN_PROBE_DELAY;
    } else if (now >= *next_down_probe) {
        down_probe_loaded_rate = base_rate;
        down_probe_restore_limit = limit;
        --limit;
        down_probe_until = now + PROBE_DURATION;
        deficit_since.reset();
        output_credit = 0.0f;
        return;
    }

    if (probe_until) {
        if (now < *probe_until) {
            return;
        }
        probe_until.reset();
        output_credit = 0.0f;

        const f32 previous_output =
            OutputRate(probe_base_rate, probe_previous_limit, target_rate, generated_rate);
        const f32 current_output = OutputRate(base_rate, limit, target_rate, generated_rate);

        const bool throughput_regressed =
            current_output < previous_output * PROBE_THROUGHPUT_TOLERANCE;
        const bool collapsed_for_marginal_gain =
            base_rate < probe_base_rate * PROBE_BASE_COLLAPSE_RATIO &&
            current_output < previous_output * PROBE_MARGINAL_GAIN;
        const bool emulation_slowed = unloaded_base_rate > 0.0f &&
                                      base_rate < unloaded_base_rate * UNLOADED_BASE_RETENTION;

        if (throughput_regressed || collapsed_for_marginal_gain || emulation_slowed) {
            limit = probe_previous_limit;
            probe_failures = std::min(probe_failures + 1, MAX_PROBE_FAILURES);
            next_probe = now + ProbeBackoff(probe_failures);
            deficit_since.reset();
            return;
        }

        probe_failures = 0;
        next_probe = now + PROBE_STEP_DELAY;
    }

    // Another step is useless once the generation cap is already used up
    if (base_rate * static_cast<f32>(limit + 1) >= target_rate * TARGET_SATISFIED_RATIO ||
        base_rate * static_cast<f32>(limit) >= generated_rate || limit >= ceiling) {
        deficit_since.reset();
        return;
    }

    if (!deficit_since) {
        deficit_since = now;
        return;
    }
    if (now - *deficit_since < DEFICIT_DURATION) {
        return;
    }
    if (next_probe && now < *next_probe) {
        return;
    }

    probe_previous_limit = limit;
    probe_base_rate = base_rate;
    ++limit;
    probe_until = now + PROBE_DURATION;
    deficit_since.reset();
    output_credit = 0.0f;
}

void FrameGenPacer::DeferEvaluations(Clock::duration amount) {
    const auto defer = [amount](std::optional<Clock::time_point>& deadline) {
        if (deadline) {
            *deadline += amount;
        }
    };
    defer(stable_until);
    defer(probe_until);
    defer(next_probe);
    defer(down_probe_until);
    defer(next_down_probe);
    deficit_since.reset();
}

void FrameGenPacer::Stabilize(Clock::time_point now) {
    stable_until = now + STABILIZATION_DURATION;
    if (down_probe_until) {
        limit = down_probe_restore_limit;
        down_probe_until.reset();
    }
    next_down_probe.reset();
    probe_until.reset();
    deficit_since.reset();
    smoothed_interval = 0.0f;
    output_credit = 0.0f;
    generated_credit = 0.0f;
}

void FrameGenPacer::Reset() {
    last_frame.reset();
    stable_until.reset();
    probe_until.reset();
    next_probe.reset();
    deficit_since.reset();
    down_probe_until.reset();
    next_down_probe.reset();
    smoothed_interval = 0.0f;
    output_credit = 0.0f;
    generated_credit = 0.0f;
    probe_base_rate = 0.0f;
    unloaded_base_rate = 0.0f;
    down_probe_loaded_rate = 0.0f;
    down_probe_restore_limit = 0;
    issued_generations = 0;
    probe_previous_limit = 0;
    limit = 0;
    probe_failures = 0;
}

} // namespace Vulkan
