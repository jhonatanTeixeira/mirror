// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <chrono>
#include <optional>
#include <span>
#include <unordered_map>

#include "video_core/vulkan_common/vulkan_wrapper.h"

import common.types;

namespace Vulkan {

/// Learns which images every frame redraws from scratch and, while the game runs slower than it
/// could, leaves out the draws that only produce such images on every other frame. The skipped
/// frames are not presented, so what they would have drawn is never seen.
class SmartFrameSkip {
public:
    /// Called at the end of each guest frame. Returns true when the frame that just ended had
    /// draws left out and must not be presented.
    bool EndFrame();

    /// Whether draws producing discardable images are being left out in the current frame
    [[nodiscard]] bool Skipping() const noexcept {
        return skipping;
    }

    /// Whether frames are being left out at all right now
    [[nodiscard]] bool Active() const noexcept {
        return enabled && mode != Mode::Off;
    }

    /// Whether the setting is on; access tracking only runs while it is
    [[nodiscard]] bool Tracking() const noexcept {
        return enabled;
    }

    /// Frames left out right before the frame being presented
    [[nodiscard]] u32 SkippedFrames() const noexcept {
        return filled;
    }

    void NoteRead(VkImage image);

    /// overwrite: the write replaces what the image held, instead of building on it
    void NoteWrite(VkImage image, bool overwrite);

    /// Whether every image is rewritten from scratch each frame before anything reads it
    [[nodiscard]] bool AllDiscardable(std::span<const VkImage> images) const;

    void NoteSkippedDraw() noexcept {
        ++skipped_draws;
    }

    /// The game read back how many samples passed the depth test
    void NoteOcclusionQuery() noexcept {
        last_occlusion_query = frame;
    }

    /// Whether draws counting samples feed queries the game recently read
    [[nodiscard]] bool OcclusionQueriesInUse() const noexcept {
        return frame - last_occlusion_query < OCCLUSION_QUERY_FRAMES;
    }

private:
    using Clock = std::chrono::steady_clock;

    static constexpr u64 OCCLUSION_QUERY_FRAMES = 120;

    u64 frame{OCCLUSION_QUERY_FRAMES};
    u64 last_occlusion_query{};

    enum class Mode { Off, Probe, On };

    void SetMode(Mode new_mode, Clock::time_point now);
    void OnWindow(f32 rate, Clock::time_point now);
    [[nodiscard]] f32 TargetRate() const;

    // 1: first access this frame replaced the contents, 2: it read them
    std::unordered_map<VkImage, u8> frame_access;
    std::unordered_map<VkImage, u32> overwrite_streak;

    Clock::time_point window_start{};
    u32 window_frames{};
    bool window_settling{true};
    Clock::time_point next_probe{};
    f32 base_rate{};
    u32 failed_probes{};
    Clock::time_point recheck_at{};
    Mode mode{Mode::Off};
    std::optional<Clock::time_point> last_frame;
    f32 debt{};
    f32 peak_rate{};
    u32 skip_history{};

    u64 total_dropped{};
    u64 probe_dropped_mark{};
    u32 skipped_draws{};
    u32 dropped_run{};
    u32 filled{};
    bool skipping{};
    bool enabled{};
};

} // namespace Vulkan
