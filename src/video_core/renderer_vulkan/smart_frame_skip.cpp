// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bit>

#include "common/logging.h"
#include "video_core/renderer_vulkan/smart_frame_skip.h"

import common.settings;

namespace Vulkan {

namespace {

// Frames in a row an image has to be rewritten from scratch before its draws can be left out
constexpr u32 MIN_OVERWRITE_STREAK = 8;
constexpr u32 MAX_TRACKED_IMAGES = 8192;
constexpr std::chrono::milliseconds WINDOW{2000};
// Skipping has to raise the guest frame rate by this much to stay on
constexpr f32 REQUIRED_GAIN = 1.08f;
// Below this share of its target rate the game is assumed to run slower than it should
constexpr f32 SLOW_RATIO = 0.93f;
// Frames the percentage limit is counted over
constexpr u32 PERCENT_WINDOW = 20;
constexpr std::chrono::seconds RECHECK_INTERVAL{15};
constexpr std::chrono::seconds PROBE_BACKOFF{10};
constexpr std::chrono::seconds MAX_PROBE_BACKOFF{120};

} // Anonymous namespace

void SmartFrameSkip::NoteRead(VkImage image) {
    const auto [it, inserted] = frame_access.try_emplace(image, u8{2});
    if (inserted) {
        overwrite_streak.erase(image);
    }
}

void SmartFrameSkip::NoteWrite(VkImage image, bool overwrite) {
    const auto [it, inserted] = frame_access.try_emplace(image, overwrite ? u8{1} : u8{2});
    if (inserted && !overwrite) {
        overwrite_streak.erase(image);
    }
}

bool SmartFrameSkip::AllDiscardable(std::span<const VkImage> images) const {
    for (const VkImage image : images) {
        if (const auto access = frame_access.find(image);
            access != frame_access.end() && access->second == 2) {
            return false;
        }
        const auto streak = overwrite_streak.find(image);
        if (streak == overwrite_streak.end() || streak->second < MIN_OVERWRITE_STREAK) {
            return false;
        }
    }
    return true;
}

bool SmartFrameSkip::EndFrame() {
    ++frame;
    const bool dropped = skipping && skipped_draws != 0;
    skipped_draws = 0;
    if (dropped) {
        ++dropped_run;
        ++total_dropped;
    } else {
        filled = dropped_run;
        dropped_run = 0;
    }

    for (const auto& [image, access] : frame_access) {
        if (access == 1) {
            u32& streak = overwrite_streak[image];
            streak = (std::min)(streak + 1, MIN_OVERWRITE_STREAK * 4);
        }
    }
    frame_access.clear();
    if (overwrite_streak.size() > MAX_TRACKED_IMAGES) {
        overwrite_streak.clear();
    }

    const bool was_enabled = enabled;
    enabled = Settings::values.smart_frameskip.GetValue();
    const Clock::time_point now = Clock::now();
    if (!enabled) {
        if (was_enabled) {
            overwrite_streak.clear();
            mode = Mode::Off;
            failed_probes = 0;
        }
        skipping = false;
        return dropped;
    }
    if (!was_enabled) {
        SetMode(Mode::Off, now);
        next_probe = now;
    }
    ++window_frames;
    const auto elapsed = now - window_start;
    if (elapsed >= WINDOW) {
        const f32 rate =
            static_cast<f32>(window_frames) / std::chrono::duration<f32>(elapsed).count();
        window_start = now;
        window_frames = 0;
        if (window_settling) {
            window_settling = false;
        } else {
            OnWindow(rate, now);
        }
    }

    const f32 interval =
        last_frame ? std::chrono::duration<f32>(now - *last_frame).count() : 0.0f;
    last_frame = now;
    skip_history = ((skip_history << 1) | (dropped ? 1U : 0U)) & ((1U << PERCENT_WINDOW) - 1);
    if (mode == Mode::Off) {
        debt = 0.0f;
        skipping = false;
        return dropped;
    }
    // Skip only while the game falls behind its target rate, within the chosen limit
    const f32 target_interval = 1.0f / TargetRate();
    debt = std::clamp(debt + interval - target_interval, -2.0f * target_interval,
                      4.0f * target_interval);
    bool allowed;
    if (Settings::values.smart_frameskip_percent_mode.GetValue()) {
        const u32 percent = Settings::values.smart_frameskip_max_percent.GetValue();
        // Spread the skipped frames instead of skipping a burst of them
        const u32 max_run = (std::max)(1U, (percent + (100 - percent) - 1) / (100 - percent));
        const u32 skipped = static_cast<u32>(std::popcount(skip_history));
        allowed = dropped_run < max_run && (skipped + 1) * 100 <= percent * PERCENT_WINDOW;
    } else {
        allowed = dropped_run < Settings::values.smart_frameskip_max_frames.GetValue();
    }
    skipping = debt > 0.0f && allowed;
    return dropped;
}

f32 SmartFrameSkip::TargetRate() const {
    // Games run at 60 or 30 frames per second; the fastest rate seen tells which
    return peak_rate > 40.0f ? 60.0f : 30.0f;
}

void SmartFrameSkip::SetMode(Mode new_mode, Clock::time_point now) {
    mode = new_mode;
    window_settling = true;
    window_start = now;
    window_frames = 0;
}

void SmartFrameSkip::OnWindow(f32 rate, Clock::time_point now) {
    switch (mode) {
    case Mode::Off:
        peak_rate = (std::max)(rate, peak_rate * 0.98f);
        if (now >= next_probe && rate < TargetRate() * SLOW_RATIO) {
            base_rate = rate;
            probe_dropped_mark = total_dropped;
            SetMode(Mode::Probe, now);
        }
        break;
    case Mode::Probe:
        if (rate >= base_rate * REQUIRED_GAIN && total_dropped != probe_dropped_mark) {
            LOG_INFO(Render_Vulkan, "Smart frame skip on: {:.1f} -> {:.1f} fps", base_rate, rate);
            failed_probes = 0;
            recheck_at = now + RECHECK_INTERVAL;
            SetMode(Mode::On, now);
        } else {
            const auto backoff =
                (std::min)(PROBE_BACKOFF * (1U << (std::min)(failed_probes, 4U)), MAX_PROBE_BACKOFF);
            ++failed_probes;
            next_probe = now + backoff;
            SetMode(Mode::Off, now);
        }
        break;
    case Mode::On:
        if (now >= recheck_at) {
            // Measure the game without skipping again, the scene may have changed
            next_probe = now;
            SetMode(Mode::Off, now);
        }
        break;
    }
}

} // namespace Vulkan
