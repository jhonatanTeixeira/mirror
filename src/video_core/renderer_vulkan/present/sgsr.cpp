// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cmath>
#include <cstdint>

//#include "video_core/sgsr.h"
#include "video_core/host_shaders/sgsr1_shader_mobile_frag_spv.h"
#include "video_core/host_shaders/sgsr1_shader_mobile_edge_direction_frag_spv.h"
#include "video_core/host_shaders/sgsr1_shader_vert_spv.h"
#include "video_core/renderer_vulkan/present/sgsr.h"
#include "video_core/renderer_vulkan/present/util.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include "video_core/vulkan_common/vulkan_device.h"

import common.types;
import common.settings;
import common;

namespace Vulkan {

using PushConstants = std::array<u32, 4 + 2 + 2 + 1>;

namespace {
constexpr VkFormat OUTPUT_FORMAT = VK_FORMAT_R8G8B8A8_UNORM;
// Upscaling further gains little detail, so the bilinear window pass does the rest
constexpr f32 MAX_UPSCALE = 2.0f;
} // Anonymous namespace

SGSR::SGSR(const Device& device, MemoryAllocator& memory_allocator, size_t image_count, VkExtent2D extent, bool edge_dir)
    : m_memory_allocator{memory_allocator}
    , m_image_count{image_count}
    , m_extent{extent}
    , m_edge_dir{edge_dir}
{
    // Not finished yet initializing at ctor time?
    m_dynamic_images.resize(m_image_count);
    for (auto& images : m_dynamic_images) {
        images.image = CreateWrappedImage(m_memory_allocator, m_extent, OUTPUT_FORMAT);
        images.image_view = CreateWrappedImageView(device, images.image, OUTPUT_FORMAT);
    }

    m_renderpass = CreateWrappedRenderPass(device, OUTPUT_FORMAT);
    for (auto& images : m_dynamic_images)
        images.framebuffer = CreateWrappedFramebuffer(device, m_renderpass, images.image_view, m_extent);

    m_sampler = CreateBilinearSampler(device);
    m_vert_shader = BuildShader(device, SGSR1_SHADER_VERT_SPV);
    m_stage_shader = m_edge_dir
        ? BuildShader(device, SGSR1_SHADER_MOBILE_EDGE_DIRECTION_FRAG_SPV)
        : BuildShader(device, SGSR1_SHADER_MOBILE_FRAG_SPV);
    // 2 descriptors, 2 descriptor sets per invocation
    m_descriptor_pool = CreateWrappedDescriptorPool(device,  m_image_count, m_image_count);
    m_descriptor_set_layout = CreateWrappedDescriptorSetLayout(device, {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER});

    VkDescriptorSetLayout layout = *m_descriptor_set_layout;
    for (auto& images : m_dynamic_images)
        images.descriptor_sets = CreateWrappedDescriptorSets(m_descriptor_pool, layout);

    const VkPushConstantRange range{
        .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        .offset = 0,
        .size = sizeof(PushConstants),
    };
    VkPipelineLayoutCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .setLayoutCount = 1,
        .pSetLayouts = m_descriptor_set_layout.address(),
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &range,
    };
    m_pipeline_layout = device.GetLogical().CreatePipelineLayout(ci);
    m_stage_pipeline = CreateWrappedPipeline(device, m_renderpass, m_pipeline_layout, std::tie(m_vert_shader, m_stage_shader));
}

void SGSR::UpdateDescriptorSets(const Device& device, VkImageView image_view, size_t image_index) {
    Images& images = m_dynamic_images[image_index];
    std::vector<VkDescriptorImageInfo> image_infos;
    std::vector<VkWriteDescriptorSet> updates;
    image_infos.reserve(1);
    updates.push_back(CreateWriteDescriptorSet(image_infos, *m_sampler, image_view, images.descriptor_sets[0], 0));
    device.GetLogical().UpdateDescriptorSets(updates, {});
}

void SGSR::UploadImages(const Device& device, Scheduler& scheduler) {
    if (!m_images_ready) {
        scheduler.Record([&](vk::CommandBuffer cmdbuf) {
            for (auto& image : m_dynamic_images)
                ClearColorImage(cmdbuf, *image.image);
        });
        scheduler.Finish();
        m_images_ready = true;
    }
}

VkImageView SGSR::Draw(const Device& device, Scheduler& scheduler, size_t image_index, VkImage source_image, VkImageView source_image_view, VkExtent2D input_image_extent, const Common::Rectangle<f32>& crop_rect) {
    Images& images = m_dynamic_images[image_index];
    auto const output_image = *images.image;
    auto const descriptor_set = images.descriptor_sets[0];
    auto const framebuffer = *images.framebuffer;
    auto const pipeline = *m_stage_pipeline;

    VkPipelineLayout layout = *m_pipeline_layout;
    VkRenderPass renderpass = *m_renderpass;
    VkExtent2D extent = m_extent;

    const f32 input_image_width = f32(input_image_extent.width);
    const f32 input_image_height = f32(input_image_extent.height);
    const f32 crop_width = (crop_rect.right - crop_rect.left) * input_image_width;
    const f32 crop_height = (crop_rect.bottom - crop_rect.top) * input_image_height;
    // Flipped crops have negative sizes, clamp before converting to unsigned
    const auto upscaled_size = [](f32 size, u32 limit) {
        const f32 upscaled = std::ceil(std::abs(size) * MAX_UPSCALE);
        return static_cast<u32>(std::clamp(upscaled, 1.0f, static_cast<f32>(limit)));
    };
    const VkExtent2D output_extent{
        .width = upscaled_size(crop_width, extent.width),
        .height = upscaled_size(crop_height, extent.height),
    };
    // A margin keeps the texels next to the output valid for the bilinear window pass
    const VkExtent2D render_extent{
        .width = (std::min)(output_extent.width + 1, extent.width),
        .height = (std::min)(output_extent.height + 1, extent.height),
    };
    m_output_crop = {0.0f, 0.0f, f32(output_extent.width) / f32(extent.width),
                     f32(output_extent.height) / f32(extent.height)};
    const f32 margin_x = f32(render_extent.width) / f32(output_extent.width);
    const f32 margin_y = f32(render_extent.height) / f32(output_extent.height);
    const f32 resize_x = crop_width / input_image_width;
    const f32 resize_y = crop_height / input_image_height;
    // Flipped axes start at the margin, so their origin moves back by the margin
    const f32 offset_x = (std::min)(crop_rect.left, crop_rect.right) +
                         (resize_x < 0.0f ? resize_x * (margin_x - 1.0f) : 0.0f);
    const f32 offset_y = (std::min)(crop_rect.top, crop_rect.bottom) +
                         (resize_y < 0.0f ? resize_y * (margin_y - 1.0f) : 0.0f);
    static constexpr f32 EDGE_SHARPNESS_MAX = 2.0f;
    const f32 edge_sharpness =
        EDGE_SHARPNESS_MAX - f32(Settings::values.fsr_sharpening_slider.GetValue()) / 200.0f;

    // layout( push_constant ) uniform constants {
    //     highp vec4 ViewportInfo[1];
    //     highp vec2 ResizeFactor;
    //     highp vec2 CropOffset;
    //     highp float EdgeSharpness;
    // };
    PushConstants viewport_con{};
    viewport_con[0] = std::bit_cast<u32>(1.f / input_image_width);
    viewport_con[1] = std::bit_cast<u32>(1.f / input_image_height);
    viewport_con[2] = std::bit_cast<u32>(input_image_width);
    viewport_con[3] = std::bit_cast<u32>(input_image_height);
    viewport_con[4] = std::bit_cast<u32>(resize_x * margin_x);
    viewport_con[5] = std::bit_cast<u32>(resize_y * margin_y);
    viewport_con[6] = std::bit_cast<u32>(offset_x);
    viewport_con[7] = std::bit_cast<u32>(offset_y);
    viewport_con[8] = std::bit_cast<u32>(edge_sharpness);

    UploadImages(device, scheduler);
    UpdateDescriptorSets(device, source_image_view, image_index);

    scheduler.RequestOutsideRenderPassOperationContext();
    scheduler.Record([=](vk::CommandBuffer cmdbuf) {
        TransitionImageLayout(cmdbuf, source_image, VK_IMAGE_LAYOUT_GENERAL);
        TransitionImageLayout(cmdbuf, output_image, VK_IMAGE_LAYOUT_GENERAL);
        BeginRenderPass(cmdbuf, renderpass, framebuffer, render_extent);
        cmdbuf.BindPipeline(VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        cmdbuf.BindDescriptorSets(VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, descriptor_set, {});
        cmdbuf.PushConstants(layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, viewport_con);
        cmdbuf.Draw(3, 1, 0, 0);
        cmdbuf.EndRenderPass();
        TransitionImageLayout(cmdbuf, output_image, VK_IMAGE_LAYOUT_GENERAL);
    });
    return *images.image_view;
}

} // namespace Vulkan
