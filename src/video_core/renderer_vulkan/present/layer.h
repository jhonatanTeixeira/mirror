// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2024 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <optional>
#include <variant>

#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"
#include "video_core/renderer_vulkan/present/fsr.h"
#include "video_core/renderer_vulkan/present/sgsr.h"
#include "video_core/renderer_vulkan/present/fxaa.h"
#ifdef HAS_RESHADE
#include "video_core/renderer_vulkan/present/post_process.h"
#endif
#include "video_core/renderer_vulkan/present/smaa.h"

import common;
import common.settings;
import common.nvnflinger;
import common.frontend;

struct PresentFilters;

namespace Tegra {
struct FramebufferConfig;
}

namespace Vulkan {

class AntiAliasPass;
class Device;
class MemoryAllocator;
struct PresentPushConstants;
class RasterizerVulkan;
class Scheduler;

// Region of the guest image a layer last presented, before any upscaling
struct FrameGenSource {
    VkImage image{};
    std::array<VkOffset3D, 2> region{};
    VkExtent2D extent{};
};

class Layer final {
public:
    explicit Layer(const Device& device, MemoryAllocator& memory_allocator, Scheduler& scheduler,
                   Tegra::MaxwellDeviceMemoryManager& device_memory, size_t image_count,
                   VkExtent2D output_size, VkDescriptorSetLayout layout,
                   const PresentFilters& filters);
    ~Layer();

    void ConfigureDraw(const Device& device, PresentPushConstants* out_push_constants,
                       VkDescriptorSet* out_descriptor_set, RasterizerVulkan& rasterizer,
                       VkSampler sampler, size_t image_index,
                       const Tegra::FramebufferConfig& framebuffer,
                       const Layout::FramebufferLayout& layout);

    [[nodiscard]] const std::optional<FrameGenSource>& GetFrameGenSource() const {
        return frame_gen_source;
    }

    // While set, the next draws present this image in place of the guest framebuffer
    void SetGeneratedSource(VkImage image, VkImageView view, VkExtent2D extent) {
        generated_image = image;
        generated_view = view;
        generated_extent = extent;
    }

private:
    void Upscale(const Device& device, size_t image_index, bool is_applet, VkImage source_image,
                 VkImageView& source_image_view, VkExtent2D render_extent,
                 Common::Rectangle<f32>& crop_rect);

    void CreateDescriptorPool(const Device& device);
    void CreateDescriptorSets(const Device& device, VkDescriptorSetLayout layout);
    void CreateStagingBuffer(const Device& device, const Tegra::FramebufferConfig& framebuffer);
    void CreateRawImages(const Device& device, const Tegra::FramebufferConfig& framebuffer);

    void RefreshResources(const Device& device, const Tegra::FramebufferConfig& framebuffer);
    void SetAntiAliasPass(const Device& device);
#ifdef HAS_RESHADE
    void SetPostProcessPass(const Device& device, bool is_applet);
#endif
    void ReleaseRawImages();

    u64 CalculateBufferSize(const Tegra::FramebufferConfig& framebuffer) const;
    u64 GetRawImageOffset(const Tegra::FramebufferConfig& framebuffer, size_t image_index) const;

    void SetMatrixData(const Device& device, PresentPushConstants& data, const Layout::FramebufferLayout& layout) const;
    void SetVertexData(const Device& device, PresentPushConstants& data, const Layout::FramebufferLayout& layout, const Common::Rectangle<f32>& crop) const;
    void UpdateDescriptorSet(const Device& device, VkImageView image_view, VkSampler sampler, size_t image_index);
    void UpdateRawImage(const Tegra::FramebufferConfig& framebuffer, size_t image_index);

private:
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;
    Tegra::MaxwellDeviceMemoryManager& device_memory;
    const PresentFilters& filters;
    const size_t image_count{};
    vk::DescriptorPool descriptor_pool{};
    vk::DescriptorSets descriptor_sets{};

    vk::Buffer buffer{};
    std::vector<vk::Image> raw_images{};
    std::vector<vk::ImageView> raw_image_views{};
    u32 raw_width{};
    u32 raw_height{};
    Service::android::PixelFormat pixel_format{};

    Settings::AntiAliasing anti_alias_setting{};
    std::variant<std::monostate, FXAA, SMAA> anti_alias{};
    std::variant<std::monostate, SGSR, FSR> sr_filter{};
#ifdef HAS_RESHADE
    std::optional<PostProcessChain> post_process{};
    u64 post_process_generation{};
    bool post_process_enabled{};
    VkExtent2D post_process_extent{};
#endif
    std::vector<u64> resource_ticks{};

    std::optional<FrameGenSource> frame_gen_source{};
    VkImage generated_image{};
    VkImageView generated_view{};
    VkExtent2D generated_extent{};
};

} // namespace Vulkan
