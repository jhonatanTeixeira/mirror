// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <optional>

#include "video_core/renderer_vulkan/present/frame_gen_pacer.h"
#include "video_core/renderer_vulkan/present/lsfg_chain.h"
#include "video_core/renderer_vulkan/present/lsfg_shaders.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

import common.types;

namespace Vulkan {

class Device;
class Scheduler;
struct Frame;
struct FrameGenSource;

class FrameGen {
public:
    explicit FrameGen(MemoryAllocator& memory_allocator, Scheduler& scheduler);
    ~FrameGen();

    /// Takes the guest image before upscaling when there is one, else the presented frame
    void Process(const Device& device, Frame* frame, VkFormat format, VkExtent2D guest_extent,
                 const std::optional<FrameGenSource>& source);

    [[nodiscard]] size_t WantedGenerations(size_t capacity);

    /// Generates exactly the given number of frames next, bypassing the pacer
    void ForceGenerations(size_t count, size_t capacity);

    [[nodiscard]] size_t GeneratedFrameCount() const;

    /// Whether generated frames are guest sized and still have to be upscaled and presented
    [[nodiscard]] bool GeneratesBeforeUpscale() const {
        return built_before_upscale;
    }

    void GenerateInto(const Device& device, Frame* destination, size_t generation);

    [[nodiscard]] const LsfgImage& GenerateBeforeUpscale(const Device& device, size_t generation);

private:
    void Rebuild(const Device& device, VkExtent2D extent, VkFormat format, f32 flow_scale,
                 bool before_upscale);
    void DumpDebugImages(u64 count);

    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;

    std::optional<LsfgShaders> shaders;
    std::optional<LsfgChain> chain;
    std::array<LsfgImage, LSFG_MAX_GENERATIONS> outputs;
    FrameGenPacer pacer;
    FrameGenPlan plan{};
    VkExtent2D peak_guest_extent{};
    VkExtent2D peak_source_extent{};
    VkExtent2D built_extent{};
    VkFormat built_format{VK_FORMAT_UNDEFINED};
    f32 built_flow_scale{};
    bool built_before_upscale{};
    u64 frame_count{};
    u64 last_count{};
    size_t last_generations{};
    u32 warm_streak{};
    bool generated{};
    bool unavailable{};
    bool dumped{};
};

} // namespace Vulkan
