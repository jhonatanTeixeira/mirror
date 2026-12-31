// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <span>
#include <unordered_map>

#include <boost/container/small_vector.hpp>

#include "video_core/vulkan_common/vulkan_wrapper.h"

import common.types;

namespace Vulkan {

/// Labels what each image holds with a signature of the work that produced it. A render pass
/// whose draws and inputs match what produced its images' current contents would draw them again
/// unchanged, so it is left out. Passes that never repeat stop being hashed for a while.
class SmartCache {
public:
    static u64 Mix(u64 hash, u64 value) noexcept {
        value += 0x9e3779b97f4a7c15ULL + (hash << 6) + (hash >> 2);
        value ^= value >> 30;
        value *= 0xbf58476d1ce4e5b9ULL;
        value ^= value >> 27;
        value *= 0x94d049bb133111ebULL;
        value ^= value >> 31;
        return hash ^ value;
    }

    void EndFrame();

    /// Whether the setting is on; writes to images are tracked while it is
    [[nodiscard]] bool Tracking() const noexcept {
        return enabled;
    }

    /// Whether the draws of the current pass have to be hashed
    [[nodiscard]] bool Hashing() const noexcept {
        return in_pass && hashing;
    }

    /// cleared_mask: bit i is set when the pass clears attachment i on load
    void BeginPass(VkFramebuffer framebuffer, std::span<const VkImage> images, u32 cleared_mask,
                   std::span<const VkClearValue> clear_values);

    void AddDraw(u64 signature) noexcept {
        pass_signature = Mix(pass_signature, signature);
        ++pass_draws;
    }

    void AddSignature(u64 signature) noexcept {
        pass_signature = Mix(pass_signature, signature);
    }

    /// The pass does work its signature cannot describe
    void SetUnhashable() noexcept {
        hashable = false;
    }

    /// An image written through storage in the current pass
    void AddStorageOutput(VkImage image);

    /// Signature of what an image holds; unknown contents get a fresh label
    [[nodiscard]] u64 ContentOf(VkImage image);

    /// The image was written by work the cache does not track
    void Invalidate(VkImage image);

    /// Returns true when the pass would draw exactly what its images already hold
    [[nodiscard]] bool EndPass();

private:
    struct PassStats {
        u64 cold_until{};
        u32 misses{};
        u32 backoff{};
    };

    void InvalidateOutputs();

    std::unordered_map<VkImage, u64> content;
    std::unordered_map<u64, PassStats> pass_stats;
    std::unordered_map<VkFramebuffer, u32> ordinals;

    VkFramebuffer pass_framebuffer{};
    std::array<VkImage, 9> attachments{};
    std::array<u64, 9> clear_signatures{};
    u32 num_attachments{};
    u32 pass_cleared_mask{};
    boost::container::small_vector<VkImage, 4> storage_outputs;
    u64 pass_signature{};
    u32 pass_draws{};
    bool in_pass{};
    bool hashing{};
    bool hashable{};

    u64 frame{};
    u64 next_label{1};
    bool enabled{};
};

} // namespace Vulkan
