// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>

#include "video_core/renderer_vulkan/smart_cache.h"

import common.settings;

namespace Vulkan {

namespace {

// Hashed passes in a row that draw something new before the pass is no longer hashed
constexpr u32 COLD_AFTER_MISSES = 16;
// Passes that went cold are hashed again for this many frames before going cold again
constexpr u32 RETRY_FRAMES = 4;
constexpr u32 MIN_COLD_FRAMES = 120;
constexpr u32 MAX_COLD_FRAMES = 3600;
constexpr size_t MAX_TRACKED_IMAGES = 16384;
constexpr size_t MAX_TRACKED_PASSES = 16384;

u64 HashClearValue(const VkClearValue& value) {
    u64 hash = 0xc1ea;
    for (const u32 word : value.color.uint32) {
        hash = SmartCache::Mix(hash, word);
    }
    return hash;
}

} // Anonymous namespace

void SmartCache::EndFrame() {
    ++frame;
    ordinals.clear();
    const bool was_enabled = enabled;
    enabled = Settings::values.smart_cache.GetValue();
    if (was_enabled && !enabled) {
        content.clear();
        pass_stats.clear();
    }
    if (content.size() > MAX_TRACKED_IMAGES) {
        content.clear();
    }
    if (pass_stats.size() > MAX_TRACKED_PASSES) {
        pass_stats.clear();
    }
}

void SmartCache::BeginPass(VkFramebuffer framebuffer, std::span<const VkImage> images,
                           u32 cleared_mask, std::span<const VkClearValue> clear_values) {
    in_pass = true;
    pass_framebuffer = framebuffer;
    num_attachments = static_cast<u32>((std::min)(images.size(), attachments.size()));
    std::copy_n(images.begin(), num_attachments, attachments.begin());
    pass_cleared_mask = cleared_mask;
    for (u32 i = 0; i < num_attachments; ++i) {
        clear_signatures[i] = i < clear_values.size() ? HashClearValue(clear_values[i]) : 0;
    }
    storage_outputs.clear();
    pass_signature = Mix(0x5eed, cleared_mask);
    pass_draws = 0;
    hashable = true;

    const auto ordinal = ordinals.find(framebuffer);
    const u64 key = Mix(reinterpret_cast<u64>(framebuffer),
                        ordinal != ordinals.end() ? ordinal->second : 0);
    const auto stats = pass_stats.find(key);
    hashing = stats == pass_stats.end() || stats->second.cold_until <= frame;
}

void SmartCache::AddStorageOutput(VkImage image) {
    if (!in_pass) {
        Invalidate(image);
        return;
    }
    if (std::ranges::find(storage_outputs, image) == storage_outputs.end()) {
        storage_outputs.push_back(image);
    }
}

u64 SmartCache::ContentOf(VkImage image) {
    const auto [it, inserted] = content.try_emplace(image, 0);
    if (inserted) {
        it->second = Mix(0x7e57, next_label++);
    }
    return it->second;
}

void SmartCache::Invalidate(VkImage image) {
    content.erase(image);
}

void SmartCache::InvalidateOutputs() {
    for (u32 i = 0; i < num_attachments; ++i) {
        Invalidate(attachments[i]);
    }
    for (const VkImage image : storage_outputs) {
        Invalidate(image);
    }
}

bool SmartCache::EndPass() {
    if (!in_pass) {
        return false;
    }
    in_pass = false;
    u32& ordinal = ordinals[pass_framebuffer];
    const u64 key = Mix(reinterpret_cast<u64>(pass_framebuffer), ordinal++);
    if (!hashing || !hashable) {
        InvalidateOutputs();
        return false;
    }

    std::array<u64, 9> next{};
    bool redundant = storage_outputs.empty() && num_attachments != 0 &&
                     (pass_draws != 0 || pass_cleared_mask != 0);
    for (u32 i = 0; i < num_attachments; ++i) {
        const bool cleared = ((pass_cleared_mask >> i) & 1) != 0;
        const u64 base = cleared ? clear_signatures[i] : ContentOf(attachments[i]);
        next[i] = Mix(Mix(base, pass_signature), i);
        const auto current = content.find(attachments[i]);
        redundant &= current != content.end() && current->second == next[i];
    }
    PassStats& stats = pass_stats[key];
    if (redundant) {
        stats.misses = 0;
        stats.backoff = 0;
        return true;
    }
    for (u32 i = 0; i < num_attachments; ++i) {
        content[attachments[i]] = next[i];
    }
    for (size_t i = 0; i < storage_outputs.size(); ++i) {
        const u64 base = ContentOf(storage_outputs[i]);
        content[storage_outputs[i]] = Mix(Mix(base, pass_signature), 100 + i);
    }
    if (++stats.misses >= COLD_AFTER_MISSES) {
        stats.backoff = std::clamp(stats.backoff * 2, MIN_COLD_FRAMES, MAX_COLD_FRAMES);
        stats.cold_until = frame + stats.backoff;
        stats.misses = COLD_AFTER_MISSES - RETRY_FRAMES;
    }
    return false;
}

} // namespace Vulkan
